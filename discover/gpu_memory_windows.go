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

// gpuMemoryUsedWindows returns the dedicated memory all processes use on each
// GPU, by description. GPUs with the same description share the highest value.
// The GPU libraries only count their own process on Windows.
func gpuMemoryUsedWindows() (map[string]uint64, error) {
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

	used := make(map[string]uint64)
	for i := uintptr(0); ; i++ {
		var adapter *comObject
		if factory.call(dxgiFactoryEnumAdapters, i, uintptr(unsafe.Pointer(&adapter))) != 0 {
			return used, nil
		}
		var desc dxgiAdapterDesc
		if adapter.call(dxgiAdapterGetDesc, uintptr(unsafe.Pointer(&desc))) == 0 {
			name := windows.UTF16ToString(desc.description[:])
			luid := fmt.Sprintf("luid_0x%08x_0x%08x", desc.luidHigh, desc.luidLow)
			used[name] = max(used[name], byLUID[luid])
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
