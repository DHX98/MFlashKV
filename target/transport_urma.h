/* UDMA registration backend for the same NVMe owner as the verbs target.
 * All registered kernel mappings remain owned until segment revocation. */
static char *urma_eid;
module_param(urma_eid,charp,0400);
MODULE_PARM_DESC(urma_eid,"EID of the UDMA device named by hca; all QIDs share this device");

static u32 target_state(struct kt_target *t)
{
    return t->state;
}
static bool transport_prepared(const struct kt_target *t)
{
    return t->ubdev != NULL;
}
static int urma_eid_index(struct ubcore_device *dev,const union ubcore_eid *eid)
{
    struct ubcore_eid_info *list;
    u32 i,count;
    int index=-EADDRNOTAVAIL;
    list=ubcore_get_eid_list(dev,&count);
    if(!list)return -EIO;
    for(i=0;i<count;i++)
        if(!memcmp(list[i].eid.raw,eid->raw,sizeof(eid->raw))){
            index=list[i].eid_index;
            break;
        }
    ubcore_free_eid_list(list);
    return index;
}
static int urma_region(struct kt_target *t,u32 eid_index,unsigned int index,void *mapping,
                       size_t map_bytes,void *address,u32 bytes,u32 access)
{
    struct ubcore_seg_cfg cfg={};
    struct ubcore_target_seg *seg;
    struct mflashkv_urma_region *r=&t->urma_ep.regions[index];
    cfg.va=(uintptr_t)mapping;cfg.len=map_bytes;cfg.eid_index=eid_index;
    cfg.flag.bs.non_pin=1;cfg.flag.bs.access=access;
    cfg.flag.bs.token_policy=UBCORE_TOKEN_PLAIN_TEXT;
    get_random_bytes(&cfg.token_value.token,sizeof(cfg.token_value.token));
    seg=ubcore_register_seg(t->ubdev,&cfg,NULL);
    if(IS_ERR_OR_NULL(seg))return seg?PTR_ERR(seg):-EIO;
    t->segments[index]=seg;t->registered++;
    memcpy(r->eid,seg->seg.ubva.eid.raw,sizeof(r->eid));
    r->va=seg->seg.ubva.va;r->len=seg->seg.len;
    r->attr=seg->seg.attr.value;r->token_id=seg->seg.token_id;
    r->token=cfg.token_value.token;r->addr=(uintptr_t)address;r->bytes=bytes;
    return 0;
}
static int transport_prepare_ex(struct kt_target *t,const char *target_hca,const char *eid_text)
{
    union ubcore_eid eid;
    size_t sq_bytes=(size_t)t->ep.depth*64;
    unsigned int i;
    int ret,eid_index;
    void *db;
    if(!target_hca || !target_hca[0] || !eid_text || !eid_text[0])return -EINVAL;
    if(!in6_pton(eid_text,-1,eid.raw,-1,NULL))return -EINVAL;
    t->ubdev=ubcore_get_device_by_eid(&eid,UBCORE_TRANSPORT_UB);
    if(!t->ubdev)return -ENODEV;
    if(strcmp(t->ubdev->dev_name,target_hca))return -ENODEV;
    eid_index=urma_eid_index(t->ubdev,&eid);
    if(eid_index<0)return eid_index;
    t->urma_ep.abi=MFLASHKV_URMA_ABI;
    t->urma_ep.data_chunks=t->data_chunks;
    ret=urma_region(t,eid_index,MFLASHKV_URMA_SQ,t->queues,sq_bytes,t->queues,sq_bytes,
                    UBCORE_ACCESS_READ|UBCORE_ACCESS_WRITE);
    if(ret)return ret;
    ret=urma_region(t,eid_index,MFLASHKV_URMA_CQ,t->queues+sq_bytes,(size_t)t->ep.depth*16,
                    t->queues+sq_bytes,t->ep.depth*16,UBCORE_ACCESS_READ);
    if(ret)return ret;
    for(i=0;i<t->data_chunks;i++) {
        size_t bytes=chunk_bytes(t,i);
        ret=urma_region(t,eid_index,MFLASHKV_URMA_DATA+i,t->data[i],bytes,t->data[i],bytes,
                        UBCORE_ACCESS_READ|UBCORE_ACCESS_WRITE);
        if(ret)return ret;
    }
    /* UMMU grants a complete page; expose only the logical 32-bit doorbell
     * addresses to the initiator. The page also contains adjacent doorbells. */
    for(i=0;i<2;i++) {
        db=(void *)t->bar+NVME_REG_DBS+(2*t->ep.qid+i)*t->ep.db_stride;
        ret=urma_region(t,eid_index,MFLASHKV_URMA_SQDB+i,(void *)((uintptr_t)db&PAGE_MASK),
                        PAGE_SIZE,db,4,UBCORE_ACCESS_READ|UBCORE_ACCESS_WRITE);
        if(ret)return ret;
    }
    t->urma_ep.nvme=t->ep;
    t->state=MFLASHKV_PREPARED;
    return 0;
}
static int transport_stop(struct kt_target *t)
{
    unsigned int i;
    int ret;
    t->state=MFLASHKV_FAULTED;
    for(i=0;i<MFLASHKV_URMA_REGIONS;i++)if(t->segments[i]) {
        ret=ubcore_unregister_seg(t->segments[i]);
        if(ret)return ret;
        t->segments[i]=NULL;t->registered--;
        memzero_explicit(&t->urma_ep.regions[i],sizeof(t->urma_ep.regions[i]));
    }
    if(t->ubdev){ubcore_put_device(t->ubdev);t->ubdev=NULL;}
    return 0;
}
static long urma_prepare_ioctl(unsigned long arg)
{
    struct mflashkv_urma_request *r;
    struct kt_target *t;
    int ret=0;
    r=memdup_user((void __user *)arg,sizeof(*r));
    if(IS_ERR(r))return PTR_ERR(r);
    if(r->index>=nbdfs || !r->qid || r->qid>queue_count){ret=-EINVAL;goto free;}
    mutex_lock(&target_lock);
    if(lifecycle!=READY){ret=-ENODEV;goto out;}
    t=&targets[r->index][r->qid-1];
    if(!t->ssd || created[r->index]!=queue_count){ret=-ENODEV;goto out;}
    if(t->state || transport_prepared(t)){ret=-EBUSY;goto out;}
    ret=transport_prepare_ex(t,nssd_hcas?ssd_hcas[r->index]:hca,urma_eid);
    if(ret){t->state=MFLASHKV_FAULTED;goto out;}
    r->state=target_state(t);r->registered_segments=t->registered;r->endpoint=t->urma_ep;
    if(copy_to_user((void __user *)arg,r,sizeof(*r)))ret=-EFAULT;
out:
    mutex_unlock(&target_lock);
free:
    kfree(r);return ret;
}
static int reset_urma_queue(unsigned int index,struct kt_target *t)
{
    struct kt_target *controller=&targets[index][0];
    int ret;
    ret=transport_stop(t);
    if(ret)return ret;
    ret=delete_io_queues(controller,t);
    if(ret)return ret;
    memset(t->queues,0,t->queue_bytes);
    ret=create_io_queues(controller,t);
    if(ret)return ret;
    t->state=0;
    return 0;
}
static long urma_prepare_ex_ioctl(unsigned long arg)
{
    struct mflashkv_urma_prepare_ex_request *r;
    struct kt_target *t;
    const char *target_hca;
    const char *target_eid;
    int ret=0;
    r=memdup_user((void __user *)arg,sizeof(*r));
    if(IS_ERR(r))return PTR_ERR(r);
    if(r->index>=nbdfs || !r->qid || r->qid>queue_count ||
       (r->flags & ~MFLASHKV_URMA_FLAG_RESET)){ret=-EINVAL;goto free;}
    r->hca_name[sizeof(r->hca_name)-1]='\0';
    r->eid_str[sizeof(r->eid_str)-1]='\0';
    mutex_lock(&target_lock);
    if(lifecycle!=READY){ret=-ENODEV;goto out;}
    t=&targets[r->index][r->qid-1];
    if(!t->ssd || created[r->index]!=queue_count){ret=-ENODEV;goto out;}
    if(t->state || transport_prepared(t)) {
        if(!(r->flags & MFLASHKV_URMA_FLAG_RESET)){ret=-EBUSY;goto out;}
        ret=reset_urma_queue(r->index,t);
        if(ret){t->state=MFLASHKV_FAULTED;goto out;}
    }
    target_hca=r->hca_name[0]?r->hca_name:(nssd_hcas?ssd_hcas[r->index]:hca);
    target_eid=r->eid_str[0]?r->eid_str:urma_eid;
    ret=transport_prepare_ex(t,target_hca,target_eid);
    if(ret){t->state=MFLASHKV_FAULTED;goto out;}
    r->state=target_state(t);r->registered_segments=t->registered;r->endpoint=t->urma_ep;
    if(copy_to_user((void __user *)arg,r,sizeof(*r)))ret=-EFAULT;
out:
    mutex_unlock(&target_lock);
free:
    kfree(r);return ret;
}
