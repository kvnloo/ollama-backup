package discover

import (
	"fmt"
	"strings"
	"syscall"
	"unsafe"

	"golang.org/x/sys/windows"
)

var (
	createDXGIFactory1 = windows.NewLazySystemDLL("dxgi.dll").NewProc("CreateDXGIFactory1")
	iidIDXGIFactory1   = windows.GUID{Data1: 0x770aae78, Data2: 0xf26f, Data3: 0x4dba, Data4: [8]byte{0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87}}

	gdi32                     = windows.NewLazySystemDLL("gdi32.dll")
	d3dkmtOpenAdapterFromLUID = gdi32.NewProc("D3DKMTOpenAdapterFromLuid")
	d3dkmtQueryAdapterInfo    = gdi32.NewProc("D3DKMTQueryAdapterInfo")
	d3dkmtCloseAdapter        = gdi32.NewProc("D3DKMTCloseAdapter")

	pdh                         = windows.NewLazySystemDLL("pdh.dll")
	pdhOpenQuery                = pdh.NewProc("PdhOpenQueryW")
	pdhAddEnglishCounter        = pdh.NewProc("PdhAddEnglishCounterW")
	pdhCollectQueryData         = pdh.NewProc("PdhCollectQueryData")
	pdhGetFormattedCounterArray = pdh.NewProc("PdhGetFormattedCounterArrayW")
	pdhCloseQuery               = pdh.NewProc("PdhCloseQuery")
)

const (
	pdhFmtLarge = 0x400
	pdhMoreData = 0x800007d2

	// vtable positions
	comRelease              = 2
	dxgiFactoryEnumAdapters = 7
	dxgiAdapterGetDesc      = 8
)

type comObject struct{ vtable *[16]uintptr }

//go:uintptrescapes
func (o *comObject) call(method int, args ...uintptr) uintptr {
	ret, _, _ := syscall.SyscallN(o.vtable[method], append([]uintptr{uintptr(unsafe.Pointer(o))}, args...)...)
	return ret
}

type dxgiAdapterDesc struct {
	description                                   [128]uint16
	vendorID, deviceID, subSysID, revision        uint32
	dedicatedVideo, dedicatedSystem, sharedSystem uintptr
	luidLow, luidHigh                             uint32
}

// pciID maps a DXGI adapter LUID to the PCI address used by the GPU backends.
func (d *dxgiAdapterDesc) pciID() string {
	if d3dkmtOpenAdapterFromLUID.Find() != nil || d3dkmtQueryAdapterInfo.Find() != nil || d3dkmtCloseAdapter.Find() != nil {
		return ""
	}
	open := struct{ luidLow, luidHigh, handle uint32 }{luidLow: d.luidLow, luidHigh: d.luidHigh}
	if ret, _, _ := d3dkmtOpenAdapterFromLUID.Call(uintptr(unsafe.Pointer(&open))); ret != 0 {
		return ""
	}
	defer d3dkmtCloseAdapter.Call(uintptr(unsafe.Pointer(&open.handle)))

	const kmtqaiTypeAdapterAddress = 6
	var address struct{ bus, device, function uint32 }
	query := struct {
		handle, kind uint32
		data         unsafe.Pointer
		size         uint32
	}{open.handle, kmtqaiTypeAdapterAddress, unsafe.Pointer(&address), uint32(unsafe.Sizeof(address))}
	if ret, _, _ := d3dkmtQueryAdapterInfo.Call(uintptr(unsafe.Pointer(&query))); ret != 0 {
		return ""
	}
	return fmt.Sprintf("0000:%02x:%02x.%x", address.bus, address.device, address.function)
}

// gpuMemoryUsedWindows returns the dedicated memory all processes use on each
// GPU. The GPU libraries only count their own process on Windows.
func gpuMemoryUsedWindows() ([]adapterMemory, error) {
	byLUID, err := gpuAdapterMemoryWindows()
	if err != nil {
		return nil, err
	}
	if err := createDXGIFactory1.Find(); err != nil {
		return nil, err
	}
	var factory *comObject
	if ret, _, _ := createDXGIFactory1.Call(uintptr(unsafe.Pointer(&iidIDXGIFactory1)), uintptr(unsafe.Pointer(&factory))); ret != 0 {
		return nil, fmt.Errorf("CreateDXGIFactory1 failed: %#x", ret)
	}
	defer factory.call(comRelease)

	var used []adapterMemory
	for i := uintptr(0); ; i++ {
		var adapter *comObject
		if factory.call(dxgiFactoryEnumAdapters, i, uintptr(unsafe.Pointer(&adapter))) != 0 {
			return used, nil
		}
		var desc dxgiAdapterDesc
		if adapter.call(dxgiAdapterGetDesc, uintptr(unsafe.Pointer(&desc))) == 0 {
			luid := fmt.Sprintf("luid_0x%08x_0x%08x", desc.luidHigh, desc.luidLow)
			if bytes, ok := byLUID[luid]; ok {
				used = append(used, adapterMemory{
					pciID:       desc.pciID(),
					description: windows.UTF16ToString(desc.description[:]),
					used:        bytes,
				})
			}
		}
		adapter.call(comRelease)
	}
}

// gpuAdapterMemoryWindows reads the counter Task Manager shows as dedicated GPU
// memory, by adapter LUID.
func gpuAdapterMemoryWindows() (map[string]uint64, error) {
	if err := pdh.Load(); err != nil {
		return nil, err
	}
	var query, counter uintptr
	if ret, _, _ := pdhOpenQuery.Call(0, 0, uintptr(unsafe.Pointer(&query))); ret != 0 {
		return nil, fmt.Errorf("PdhOpenQuery failed: %#x", ret)
	}
	defer pdhCloseQuery.Call(query)

	path, err := windows.UTF16PtrFromString(`\GPU Adapter Memory(*)\Dedicated Usage`)
	if err != nil {
		return nil, err
	}
	if ret, _, _ := pdhAddEnglishCounter.Call(query, uintptr(unsafe.Pointer(path)), 0, uintptr(unsafe.Pointer(&counter))); ret != 0 {
		return nil, fmt.Errorf("PdhAddEnglishCounter failed: %#x", ret)
	}
	if ret, _, _ := pdhCollectQueryData.Call(query); ret != 0 {
		return nil, fmt.Errorf("PdhCollectQueryData failed: %#x", ret)
	}

	type item struct {
		name   *uint16
		status uint32
		value  int64
	}
	var size, count uint32
	if ret, _, _ := pdhGetFormattedCounterArray.Call(counter, pdhFmtLarge, uintptr(unsafe.Pointer(&size)), uintptr(unsafe.Pointer(&count)), 0); ret != pdhMoreData {
		return nil, fmt.Errorf("PdhGetFormattedCounterArray failed: %#x", ret)
	}
	// The names follow the items in the same buffer.
	items := make([]item, uintptr(size)/unsafe.Sizeof(item{})+1)
	if ret, _, _ := pdhGetFormattedCounterArray.Call(counter, pdhFmtLarge, uintptr(unsafe.Pointer(&size)), uintptr(unsafe.Pointer(&count)), uintptr(unsafe.Pointer(&items[0]))); ret != 0 {
		return nil, fmt.Errorf("PdhGetFormattedCounterArray failed: %#x", ret)
	}

	used := make(map[string]uint64)
	for _, it := range items[:count] {
		luid, _, _ := strings.Cut(strings.ToLower(windows.UTF16PtrToString(it.name)), "_phys_")
		used[luid] += uint64(max(it.value, 0))
	}
	return used, nil
}
