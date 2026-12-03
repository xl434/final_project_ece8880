// Workaround: Vivado 2024.2 crashes inside the system libudev
// (udev_enumerate_scan_devices -> realloc) on this Ubuntu 24.04 server. Its
// license/host-info code (libXil_lmgr11.so) dlopen()s libudev.so.1 and looks up
// the functions below. This stand-in library reports an empty device list.
// kernels/spatial/build_hw.sh builds it as build/fakeudev/libudev.so.1 and
// puts that directory first in LD_LIBRARY_PATH for v++ (Vivado appends the
// user's LD_LIBRARY_PATH, and dlopen searches it before the system library;
// LD_PRELOAD does not help because the library is opened with dlopen):
//   gcc -shared -fPIC -O2 -Wl,-soname,libudev.so.1 udev_shim.c -o libudev.so.1
#include <stddef.h>

static int dummy;
#define OBJ ((void*)&dummy)

void* udev_new(void) { return OBJ; }
void* udev_unref(void* u) { (void)u; return NULL; }
void* udev_ref(void* u) { return u; }
void* udev_enumerate_new(void* u) { (void)u; return OBJ; }
void* udev_enumerate_unref(void* e) { (void)e; return NULL; }
int udev_enumerate_add_match_subsystem(void* e, const char* s) { (void)e; (void)s; return 0; }
int udev_enumerate_scan_devices(void* e) { (void)e; return 0; }
int udev_enumerate_scan_subsystems(void* e) { (void)e; return 0; }
void* udev_enumerate_get_list_entry(void* e) { (void)e; return NULL; }  // empty list
void* udev_list_entry_get_next(void* l) { (void)l; return NULL; }
const char* udev_list_entry_get_name(void* l) { (void)l; return NULL; }
const char* udev_list_entry_get_value(void* l) { (void)l; return NULL; }
void* udev_device_new_from_syspath(void* u, const char* p) { (void)u; (void)p; return NULL; }
void* udev_device_unref(void* d) { (void)d; return NULL; }
const char* udev_device_get_devnode(void* d) { (void)d; return NULL; }
const char* udev_device_get_devpath(void* d) { (void)d; return NULL; }
const char* udev_device_get_devtype(void* d) { (void)d; return NULL; }
const char* udev_device_get_subsystem(void* d) { (void)d; return NULL; }
const char* udev_device_get_sysname(void* d) { (void)d; return NULL; }
const char* udev_device_get_sysnum(void* d) { (void)d; return NULL; }
const char* udev_device_get_syspath(void* d) { (void)d; return NULL; }
void* udev_device_get_devlinks_list_entry(void* d) { (void)d; return NULL; }
void* udev_device_get_properties_list_entry(void* d) { (void)d; return NULL; }
