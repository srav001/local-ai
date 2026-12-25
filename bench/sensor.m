// Read the same host counters without spawning ioreg, vm_stat, sysctl and pmset for every sample.
#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#import <IOKit/ps/IOPowerSources.h>
#import <IOKit/ps/IOPSKeys.h>
#import <mach/mach.h>
#import <sys/sysctl.h>

int sample_host(int64_t *out) {
    @autoreleasepool {
        vm_statistics64_data_t vm;
        mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
        host_t host = mach_host_self();
        kern_return_t status = host_statistics64(host, HOST_VM_INFO64, (host_info64_t)&vm, &count);
        mach_port_deallocate(mach_task_self(), host);
        if (status != KERN_SUCCESS) return 1;
        struct xsw_usage swap;
        int pressure;
        size_t n = sizeof(swap);
        if (sysctlbyname("vm.swapusage", &swap, &n, NULL, 0)) return 2;
        n = sizeof(pressure);
        if (sysctlbyname("kern.memorystatus_vm_pressure_level", &pressure, &n, NULL, 0)) return 3;
        io_service_t gpu = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("AGXAccelerator"));
        if (!gpu) return 4;
        NSDictionary *stats = CFBridgingRelease(IORegistryEntryCreateCFProperty(
            gpu, CFSTR("PerformanceStatistics"), kCFAllocatorDefault, 0));
        IOObjectRelease(gpu);
        NSNumber *resident = stats[@"In use system memory"];
        if (!resident) return 5;
        CFTypeRef power = IOPSCopyPowerSourcesInfo();
        if (!power) return 6;
        NSString *source = (__bridge NSString *)IOPSGetProvidingPowerSourceType(power);
        int percent = -1;
        NSArray *supplies = CFBridgingRelease(IOPSCopyPowerSourcesList(power));
        for (id battery in supplies) {
            NSDictionary *details = (__bridge NSDictionary *)IOPSGetPowerSourceDescription(power, (__bridge CFTypeRef)battery);
            if ([details[@kIOPSTypeKey] isEqual:@kIOPSInternalBatteryType]) {
                int max = [details[@kIOPSMaxCapacityKey] intValue];
                if (max) percent = 100 * [details[@kIOPSCurrentCapacityKey] intValue] / max;
            }
        }
        CFRelease(power);
        int64_t page = vm_kernel_page_size;
        out[0] = ((int64_t)vm.internal_page_count + vm.wire_count + vm.compressor_page_count - vm.purgeable_count) * page;
        out[1] = (vm.active_count + vm.inactive_count + vm.speculative_count + vm.wire_count +
                  vm.compressor_page_count + vm.throttled_count) * page;
        out[2] = vm.wire_count * page;
        out[3] = vm.compressor_page_count * page;
        out[4] = swap.xsu_used;
        out[5] = vm.swapins * page;
        out[6] = vm.swapouts * page;
        out[7] = pressure;
        out[8] = NSProcessInfo.processInfo.thermalState;
        out[9] = [source isEqual:@kIOPSACPowerValue] ? 1 : [source isEqual:@kIOPSBatteryPowerValue] ? 2 : 0;
        out[10] = NSProcessInfo.processInfo.lowPowerModeEnabled;
        out[11] = percent;
        out[12] = resident.longLongValue;
        return 0;
    }
}

#import <libproc.h>
#import <sys/proc.h>
#import <sys/resource.h>
#import <unistd.h>

// A terminating helper can still accept kill(pid, 0) after its task counters
// disappear. Never treat a denied or incomplete status read as an exit.
int process_exited(pid_t pid) {
    int mib[] = {CTL_KERN, KERN_PROC, KERN_PROC_PID, pid};
    struct kinfo_proc info;
    size_t n = sizeof(info);
    if (sysctl(mib, 4, &info, &n, NULL, 0)) return 0;
    return n == 0 || (n == sizeof(info) &&
        (info.kp_proc.p_stat == SZOMB || (info.kp_proc.p_flag & P_WEXIT)));
}

// The router can launch a Python worker which in turn starts a Metal engine.
int descends_from(pid_t process, pid_t ancestor) {
    while (process > 1) {
        if (process == ancestor) return 1;
        struct proc_bsdinfo info;
        if (proc_pidinfo(process, PROC_PIDTBSDINFO, 0, &info, sizeof(info)) != sizeof(info)) break;
        if (info.pbi_ppid == process) break;
        process = info.pbi_ppid;
    }
    return 0;
}

// Custom inference programs can have generic process names. Include large
// memory users in the CPU check without collecting command lines or paths.
static bool large_workload(pid_t pid) {
    struct rusage_info_v0 usage;
    if (proc_pid_rusage(pid, RUSAGE_INFO_V0, (rusage_info_t *)&usage) != 0) return false;
    const uint64_t limit = 1ULL << 30;
    return usage.ri_phys_footprint >= limit || usage.ri_resident_size >= limit;
}

int inference_pids(int *matches, int capacity, pid_t session) {
    int size = proc_listallpids(NULL, 0) + 64;
    pid_t *pids = calloc(size, sizeof(pid_t));
    if (!pids) return -1;
    int n = proc_listallpids(pids, size * sizeof(pid_t));
    int count = 0;
    for (int i = 0; i < n && count < capacity; i++) {
        if (session) {
            if (pids[i] > 1 && pids[i] != session && getsid(pids[i]) == session)
                matches[count++] = pids[i];
            continue;
        }
        char name[128];
        if (large_workload(pids[i]) ||
            (proc_name(pids[i], name, sizeof(name)) > 0 &&
             (!strcmp(name, "llama-server") || !strncmp(name, "SkydiveEngine", sizeof("SkydiveEngine") - 1) ||
              !strcmp(name, "tensorfold-native")))) matches[count++] = pids[i];
    }
    free(pids);
    return n <= 0 || n >= size || count == capacity ? -1 : count;
}
