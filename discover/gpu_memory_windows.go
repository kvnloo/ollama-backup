package discover

import (
	"fmt"
	"strings"
	"unsafe"

	"golang.org/x/sys/windows"
)

var (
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
)

// The counter names already contain the adapter LUID. Query the same adapter
// for its PCI address and fallback display name.
func gpuMemoryUsedWindows() ([]adapterMemory, error) {
	byLUID, err := gpuAdapterMemoryWindows()
	if err != nil {
		return nil, err
	}
	for _, proc := range []*windows.LazyProc{d3dkmtOpenAdapterFromLUID, d3dkmtQueryAdapterInfo, d3dkmtCloseAdapter} {
		if err := proc.Find(); err != nil {
			return nil, err
		}
	}

	var used []adapterMemory
	for luid, bytes := range byLUID {
		var open struct{ low, high, handle uint32 }
		if _, err := fmt.Sscanf(luid, "luid_0x%x_0x%x", &open.high, &open.low); err != nil {
			continue
		}
		if ret, _, _ := d3dkmtOpenAdapterFromLUID.Call(uintptr(unsafe.Pointer(&open))); ret != 0 {
			continue
		}
		adapter := adapterMemory{used: bytes}
		const (
			kmtqaiTypeAdapterAddress      = 6
			kmtqaiTypeAdapterRegistryInfo = 8
		)
		var addr struct{ bus, device, function uint32 }
		if queryAdapter(open.handle, kmtqaiTypeAdapterAddress, unsafe.Pointer(&addr), unsafe.Sizeof(addr)) {
			adapter.pciID = fmt.Sprintf("0000:%02x:%02x.%x", addr.bus, addr.device, addr.function)
		}
		var info [4][windows.MAX_PATH]uint16 // adapter, BIOS, DAC and chip
		if queryAdapter(open.handle, kmtqaiTypeAdapterRegistryInfo, unsafe.Pointer(&info), unsafe.Sizeof(info)) {
			adapter.description = windows.UTF16ToString(info[0][:])
		}
		d3dkmtCloseAdapter.Call(uintptr(unsafe.Pointer(&open.handle)))
		used = append(used, adapter)
	}
	return used, nil
}

func queryAdapter(handle, kind uint32, data unsafe.Pointer, size uintptr) bool {
	query := struct {
		handle, kind uint32
		data         unsafe.Pointer
		size         uint32
	}{handle, kind, data, uint32(size)}
	ret, _, _ := d3dkmtQueryAdapterInfo.Call(uintptr(unsafe.Pointer(&query)))
	return ret == 0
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
