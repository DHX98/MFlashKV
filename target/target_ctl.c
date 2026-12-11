#include <ctype.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include "mflashkv/urma_uapi.h"
static void fail(const char *what){perror(what);exit(1);}
static unsigned int parse_id(const char *text,unsigned int first,unsigned int last)
{
    char *end;
    unsigned long value=strtoul(text,&end,0);
    if(!isdigit((unsigned char)text[0]) || *end || value<first || value>last) {
        fprintf(stderr,"Invalid ID '%s' (expected %u..%u)\n",text,first,last);
        exit(2);
    }
    return (unsigned int)value;
}
static int write_endpoint(int fd, const void *endpoint, size_t size)
{
    const unsigned char *data = endpoint;
    while (size) {
        ssize_t n = write(fd, data, size);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return n < 0 ? errno : EIO;
        data += n;
        size -= n;
    }
    return 0;
}

static void target_ioctl_opts(unsigned cmd, void *request, const char *path,
                              const void *endpoint, size_t size, int overwrite)
{
    int fd = open("/dev/mflashkv_target", O_RDWR | O_CLOEXEC);
    if (fd < 0) fail("open target");
    int output = -1;
    if (path) {
        int flags = O_CREAT | O_WRONLY | O_CLOEXEC | (overwrite ? O_TRUNC : O_EXCL);
        output = open(path, flags, 0600);
        if (output < 0) fail("create endpoint");
    }
    int error = 0;
    const char *action = "target ioctl";
    if (ioctl(fd, cmd, request) < 0) {
        error = errno;
    } else if (output >= 0) {
        action = (cmd == MFLASHKV_URMA_PREPARE || cmd == MFLASHKV_URMA_PREPARE_EX)
                     ? "write endpoint (stop target or pass --reset before retry)"
                     : "write endpoint";
        error = write_endpoint(output, endpoint, size);
    }
    if (output >= 0 && close(output) < 0 && !error)
        error = errno;
    close(fd);
    if (error) {
        if (path && !overwrite) unlink(path);
        errno = error;
        fail(action);
    }
}

static void target_ioctl(unsigned cmd, void *request, const char *path,
                         const void *endpoint, size_t size)
{
    target_ioctl_opts(cmd, request, path, endpoint, size, 0);
}

static int prepare_urma_ex(unsigned int index, unsigned int qid, const char *path,
                           const char *eid_str, const char *hca_name, int reset)
{
    if (!eid_str && !hca_name && !reset) {
        struct mflashkv_urma_request request = {.index = index, .qid = qid};
        target_ioctl(MFLASHKV_URMA_PREPARE, &request, path, &request.endpoint, sizeof(request.endpoint));
        printf("index=%u qid=%u depth=%u registered_segments=%u\n",
               index, qid, request.endpoint.nvme.depth, request.registered_segments);
        return 0;
    }
    struct mflashkv_urma_prepare_ex_request request = {
        .index = index,
        .qid = qid,
        .flags = reset ? MFLASHKV_URMA_FLAG_RESET : 0U,
    };
    if (eid_str && strlen(eid_str) >= sizeof(request.eid_str)) {
        fprintf(stderr, "EID string too long\n");
        return 2;
    }
    if (hca_name && strlen(hca_name) >= sizeof(request.hca_name)) {
        fprintf(stderr, "HCA name too long\n");
        return 2;
    }
    if (eid_str) snprintf(request.eid_str, sizeof(request.eid_str), "%s", eid_str);
    if (hca_name) snprintf(request.hca_name, sizeof(request.hca_name), "%s", hca_name);
    target_ioctl_opts(MFLASHKV_URMA_PREPARE_EX, &request, path, &request.endpoint,
                      sizeof(request.endpoint), reset);
    printf("index=%u qid=%u depth=%u registered_segments=%u reset=%d hca=%s\n",
           index, qid, request.endpoint.nvme.depth, request.registered_segments,
           reset, hca_name ? hca_name : "<default>");
    return 0;
}
int main(int argc,char **argv)
{
    struct mflashkv_request r={};unsigned cmd;
    if(argc<3){fprintf(stderr,"target_ctl stop INDEX | query|prepare|connect INDEX QID [metadata.bin] | prepare-urma [--reset] INDEX QID ENDPOINT [EID [HCA]]\n");return 2;}
    if(!strcmp(argv[1],"prepare-urma")) {
        int reset=0,argp=2;
        if(argp<argc && !strcmp(argv[argp],"--reset")){reset=1;argp++;}
        if(argc-argp<3 || argc-argp>5)return 2;
        unsigned int idx=parse_id(argv[argp],0,MFLASHKV_MAX_TARGETS-1);
        unsigned int qid=parse_id(argv[argp+1],1,MFLASHKV_QPS);
        const char *out=argv[argp+2];
        const char *eid=(argc-argp>=4)?argv[argp+3]:NULL;
        const char *hca_arg=(argc-argp>=5)?argv[argp+4]:NULL;
        return prepare_urma_ex(idx,qid,out,eid,hca_arg,reset);
    }
    r.index=parse_id(argv[2],0,MFLASHKV_MAX_TARGETS-1);
    if(!strcmp(argv[1],"stop"))cmd=MFLASHKV_STOP;
    else {
        if(argc<4)return 2;
        r.qid=parse_id(argv[3],1,MFLASHKV_QPS);
        if(!strcmp(argv[1],"query"))cmd=MFLASHKV_QUERY;
        else if(!strcmp(argv[1],"prepare"))cmd=MFLASHKV_PREPARE;
        else if(!strcmp(argv[1],"connect"))cmd=MFLASHKV_CONNECT;
        else return 2;
    }
    if ((cmd == MFLASHKV_QUERY || cmd == MFLASHKV_PREPARE) && argc > 5) return 2;
    if(cmd==MFLASHKV_CONNECT){
        if(argc!=5)return 2;
        FILE *f=fopen(argv[4],"rb");if(!f)fail("peer file");
        if(fread(&r.endpoint,sizeof(r.endpoint),1,f)!=1 || fgetc(f)!=EOF)fail("peer size");
        fclose(f);
    }
    const char *path = (cmd == MFLASHKV_QUERY || cmd == MFLASHKV_PREPARE) && argc == 5 ? argv[4] : NULL;
    target_ioctl(cmd, &r, path, &r.endpoint, sizeof(r.endpoint));
    printf("pid=%d index=%u qid=%u state=%u qpn=%u created_qps=%u initialized_qps=%u depth=%u buffer_slots=%u registered_mrs=%u setup_wrs=%u buffer=%s endpoint_bytes=%zu fd=CLOSED\n",
        getpid(),r.index,r.qid,r.state,r.endpoint.qpn,r.created_qps,r.initialized_qps,r.endpoint.depth,r.endpoint.buffer_slots,r.registered_mrs,r.setup_wrs,
        r.endpoint.buffer_kind==MFLASHKV_BUFFER_HBM?"hbm":"dram",sizeof(r.endpoint));
    return 0;
}
