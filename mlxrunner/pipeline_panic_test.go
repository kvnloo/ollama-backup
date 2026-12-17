package mlxrunner

import (
	"context"
	"fmt"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	sampler "github.com/ollama/ollama/mlxrunner/sample"
)

type panicDecoder struct {
	drained bool
}

func (*panicDecoder) next(int) ([]sampler.Result, error) { panic("decode failed") }
func (d *panicDecoder) drain() ([]sampler.Result, int, error) {
	d.drained = true
	panic("second drain")
}
func (*panicDecoder) close() {}

// In #18856, a second drain replaced the original MLX panic.
func TestDecodePreservesPanic(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		d := &panicDecoder{}
		request := request{CompletionRequest: CompletionRequest{Options: api.Options{NumPredict: 1}}}
		var failure any
		func() {
			defer func() { failure = recover() }()
			_ = driveTestDecoder(context.Background(), &Runner{}, request, &cacheSession{inputs: []int32{1}}, d, 0)
		}()
		if failure != "decode failed" {
			t.Fatalf("panic = %v, want original decode failure", failure)
		}
		if d.drained {
			t.Fatal("decoder drained after a panic")
		}
	})
}

type panicForwardModel struct{ textOnlyModel }

func (panicForwardModel) Forward(_ *batch.Batch, caches []cache.Layer) (*mlx.Array, *mlx.Array) {
	caches[0].(*fakeRewindableCache).feed([]int32{1, 2, 3})
	panic("forward failed")
}

// In #18856, cache close replaced the original panic with an offset error.
func TestGeneratePreservesPanicWithoutSavingCache(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		kv := &fakeRewindableCache{tracker: &snapshotTracker{}}
		pc := newPrefixCache([]cache.Cache{kv})
		r := &Runner{Model: panicForwardModel{}, cache: pc}
		var failure any
		func() {
			defer func() { failure = recover() }()
			mlx.Scoped(func() {
				s := &batchScheduler{r: r, slots: []*batchSlot{{cache: pc, targets: pc.caches}}}
				s.admit(request{Ctx: context.Background(), Tokens: []int32{1, 2}})
				s.step()
			})
		}()
		if failure != "forward failed" {
			t.Fatalf("panic = %v, want original forward failure", failure)
		}
		if len(pc.root.children) != 0 {
			t.Fatalf("saved %d cache paths after failed forward", len(pc.root.children))
		}
	})
}

func TestGenerateStillSavesCacheOnSuccess(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		kv := &fakeRewindableCache{tracker: &snapshotTracker{}}
		pc := newPrefixCache([]cache.Cache{kv})
		tok := newTestTokenizer(t, []int32{7})
		r := &Runner{
			Model:     &fakeMTPModel{predict: map[int32]int32{1: 2, 2: 3, 3: 7}, tok: tok},
			Tokenizer: tok,
			Sampler:   sampler.New(4096),
			cache:     pc,
		}
		request := request{
			Ctx:               context.Background(),
			Tokens:            []int32{1, 2},
			Responses:         make(chan CompletionResponse, 4),
			CompletionRequest: CompletionRequest{Options: api.Options{NumPredict: 1}},
		}
		s := &batchScheduler{r: r, slots: []*batchSlot{{cache: pc, targets: pc.caches}}}
		mlx.Scoped(func() { s.admit(request) })
		for range 10 {
			mlx.Scoped(func() { s.step() })
			if s.slots[0].request == nil {
				break
			}
		}
		if s.slots[0].request != nil {
			t.Fatal("request did not finish")
		}
		_, final := collectResponses(request.Responses)
		if !final.Done || final.EvalCount != 1 {
			t.Fatalf("final response = %+v", final)
		}
		if len(pc.root.children) != 1 {
			t.Fatalf("saved cache paths = %d, want 1", len(pc.root.children))
		}
	})
}

type panicAcceptDraftsModel struct {
	fakeMTPModel
	updateFirstCache bool
	onForward        func()
}

func (m *panicAcceptDraftsModel) NewCaches() []cache.Cache {
	return []cache.Cache{cache.NewKVCache(), cache.NewKVCache()}
}

func (m *panicAcceptDraftsModel) Forward(b *batch.Batch, caches []cache.Layer) (*mlx.Array, *mlx.Array) {
	if m.onForward != nil {
		m.onForward()
	}
	if m.updateFirstCache && len(caches) > 0 {
		if kv, ok := caches[0].(cache.Attention); ok {
			zeros := mlx.Zeros(mlx.DTypeFloat32, b.InputIDs.Dim(0), 1, b.InputIDs.Dim(1), 1)
			kv.Update(b, zeros, zeros)
		} else if rc, ok := caches[0].(*fakeRewindableCache); ok {
			rc.feed([]int32{1, 2, 3})
		}
	}
	panic("forward failed")
}

type panicCommittedDrafter struct{ nopDrafter }

func (panicCommittedDrafter) committed(*mlx.Array, *mlx.Array, int, []batch.MediaItem) {
	panic("drafter commit failed")
}

type panicBlockDraft struct{ *fakeBlockDraft }

func (d *panicBlockDraft) Forward(b *batch.Batch, _, draftCaches []cache.Layer) (*mlx.Array, *mlx.Array) {
	if len(draftCaches) > 0 && b.InputIDs != nil {
		zeros := mlx.Zeros(mlx.DTypeFloat32, b.InputIDs.Dim(0), 1, b.InputIDs.Dim(1), 1)
		draftCaches[0].(cache.Attention).Update(b, zeros, zeros)
	}
	panic("draft forward failed")
}

type panicBatchBlockDraft struct{ *panicBlockDraft }

func (d *panicBatchBlockDraft) ForwardBatch(rows []*batch.Batch, caches [][]cache.Cache) *mlx.Array {
	if len(rows) > 0 && len(caches) > 0 && len(caches[0]) > 0 {
		d.Forward(rows[0], nil, cache.Layers(caches[0]))
	}
	panic("draft forward failed")
}

type panicBatchScheduleBlockDraft struct {
	*panicBlockDraft
	failRow int
	seen    int
}

func (d *panicBatchScheduleBlockDraft) NewCaches() []cache.Cache {
	d.seen++
	if d.seen-1 == d.failRow {
		// Pre-populated schedule with a captured snapshot forces scheduleSpeculation
		// to panic inside prepareBlock while preserving the pre-existing handle.
		kv := cache.NewKVCache()
		zero := mlx.Zeros(mlx.DTypeFloat32, 1, 1, 2, 1)
		kv.PrepareSnapshots([]int{1})
		kv.Update(nil, zero, zero)
		return []cache.Cache{cache.NewKVCache(), kv}
	}
	return []cache.Cache{cache.NewKVCache()}
}

func (d *panicBatchScheduleBlockDraft) Forward(b *batch.Batch, _, draftCaches []cache.Layer) (*mlx.Array, *mlx.Array) {
	return d.fakeBlockDraft.Forward(b, nil, draftCaches)
}

func (d *panicBatchScheduleBlockDraft) ForwardBatch(rows []*batch.Batch, caches [][]cache.Cache) *mlx.Array {
	panic("unexpected ForwardBatch after prepare failure")
}

type trackedCloseSnapshot struct {
	cache.Snapshot
	closes     int
	closePanic string
}

func (s *trackedCloseSnapshot) Close() {
	s.closes++
	if s.Snapshot != nil {
		s.Snapshot.Close()
	}
	if s.closePanic != "" {
		panic(s.closePanic)
	}
}

type trackedTestCache struct {
	cache.Cache
	closePanicOnTake string
	restorePanic     string
	snaps            []*trackedCloseSnapshot
}

func (c *trackedTestCache) TakeSnapshots() []cache.Snapshot {
	raw := c.Cache.TakeSnapshots()
	for i, s := range raw {
		if s == nil {
			continue
		}
		wrapped := &trackedCloseSnapshot{Snapshot: s}
		if i == 0 && c.closePanicOnTake != "" {
			wrapped.closePanic = c.closePanicOnTake
		}
		c.snaps = append(c.snaps, wrapped)
		raw[i] = wrapped
	}
	return raw
}

func (c *trackedTestCache) Restore(s cache.Snapshot, target int) bool {
	if s != nil && c.restorePanic != "" {
		panic(c.restorePanic)
	}
	return c.Cache.Restore(s, target)
}

func (c *trackedTestCache) Batch(owners []cache.Cache) (cache.Layer, error) {
	return &trackedBatchLayer{rows: owners}, nil
}

type trackedBatchLayer struct{ rows []cache.Cache }

func (l *trackedBatchLayer) State() []*mlx.Array {
	var state []*mlx.Array
	for _, r := range l.rows {
		state = append(state, r.State()...)
	}
	return state
}

type collectiveHybridModel struct {
	*collectiveRecurrentModel
}

func (m *collectiveHybridModel) NewCaches() []cache.Cache {
	return append(m.collectiveRecurrentModel.NewCaches(), cache.NewKVCache())
}

func (m *collectiveHybridModel) Forward(b *batch.Batch, layers []cache.Layer) (*mlx.Array, *mlx.Array) {
	out, aux := m.collectiveRecurrentModel.Forward(b, layers[:1])
	kv := b.InputIDs.AsType(mlx.DTypeFloat32).Reshape(b.InputIDs.Dim(0), 1, b.InputIDs.Dim(1), 1)
	layers[1].(cache.Attention).Update(b, kv, kv)
	return out, aux
}

// Verify panic unwinding in acceptDrafts preserves the original panic even when
// replay is nil, closes captured snapshots without rewinding live offsets, and
// retains no MLX arrays or pending rollbacks.
func TestAcceptDraftsPreservesPanicWithoutReplay(t *testing.T) {
	for _, deferRollbacks := range []bool{false, true} {
		mlxtest.RunSubtest(t, fmt.Sprintf("deferRollbacks=%v", deferRollbacks), func(t *mlxtest.T) {
			mlx.DefaultStream().Synchronize()
			baseline := mlx.LiveArrays()
			func() {
				tok := newTestTokenizer(t, []int32{7})
				m := &panicAcceptDraftsModel{fakeMTPModel: fakeMTPModel{tok: tok}, updateFirstCache: true}
				r := &Runner{Model: m, Tokenizer: tok, Sampler: sampler.New(4096)}
				defer r.Sampler.Free()
				cs := m.NewCaches()
				for _, c := range cs {
					defer c.Free()
				}
				r.Sampler.Add(0, sampler.Options{Temperature: 0}, nil)
				var spec *speculationSession
				var failure any
				mlx.Scoped(func() {
					drafts := []int32{2, 3}
					spec = &speculationSession{
						spec:    &speculation{r: r, slotID: 0, targets: cs, deferRollbacks: deferRollbacks},
						drafter: nopDrafter{},
					}
					pos := 0
					defer func() { failure = recover() }()
					r.acceptDrafts([]draftRound{{
						s:          spec,
						position:   &pos,
						current:    sampler.Result{Token: mlx.FromValues([]int32{1}, 1)},
						candidates: &draftCandidates{tokens: mlx.FromValues(drafts, 1, len(drafts)), dist: r.Sampler.Distribution(0, oneHotLogits(drafts), nil)},
					}})
				})
				if failure != "forward failed" {
					t.Fatalf("panic = %v, want original forward failure", failure)
				}
				if !spec.failedVerification || spec.pendingRollback != nil {
					t.Fatalf("session state = (%v, %+v), want failedVerification=true, pendingRollback=nil", spec.failedVerification, spec.pendingRollback)
				}
				if got0, got1 := cs[0].Offset(), cs[1].Offset(); got0 != 3 || got1 != 0 {
					t.Fatalf("offsets = (%d, %d), want (3, 0) untouched on panic", got0, got1)
				}
				spec.drainRollback()
				for i, c := range cs {
					if snaps := c.TakeSnapshots(); len(snaps) != 0 {
						t.Fatalf("cache %d retained %d snapshot slots after panic", i, len(snaps))
					}
				}
			}()
			mlx.DefaultStream().Synchronize()
			if leaked := mlx.LiveArrays() - baseline; leaked != 0 {
				t.Fatalf("live MLX arrays changed by %d after panic unwind", leaked)
			}

			// Also verify snapshot handles are closed via snapshotTracker.
			tr := &snapshotTracker{}
			fc0 := &fakeRewindableCache{tracker: tr}
			fc1 := &fakeRewindableCache{tracker: tr}
			tok := newTestTokenizer(t, []int32{7})
			m := &panicAcceptDraftsModel{fakeMTPModel: fakeMTPModel{tok: tok}, updateFirstCache: true}
			r := &Runner{Model: m, Tokenizer: tok, Sampler: sampler.New(4096)}
			defer r.Sampler.Free()
			r.Sampler.Add(0, sampler.Options{Temperature: 0}, nil)
			var failure any
			mlx.Scoped(func() {
				drafts := []int32{2, 3}
				spec := &speculationSession{
					spec:    &speculation{r: r, slotID: 0, targets: []cache.Cache{fc0, fc1}, deferRollbacks: deferRollbacks},
					drafter: nopDrafter{},
				}
				pos := 0
				defer func() { failure = recover() }()
				r.acceptDrafts([]draftRound{{
					s:          spec,
					position:   &pos,
					current:    sampler.Result{Token: mlx.FromValues([]int32{1}, 1)},
					candidates: &draftCandidates{tokens: mlx.FromValues(drafts, 1, len(drafts)), dist: r.Sampler.Distribution(0, oneHotLogits(drafts), nil)},
				}})
			})
			if failure != "forward failed" {
				t.Fatalf("tracked panic = %v, want forward failed", failure)
			}
			if len(tr.all) == 0 {
				t.Fatal("expected captured fake snapshots")
			}
			for i, snap := range tr.all {
				if snap.closeCount != 1 {
					t.Fatalf("snapshot %d closeCount = %d, want 1", i, snap.closeCount)
				}
			}
		})
	}
}

// Verify a secondary panic closing a snapshot during unwind does not mask the
// original failure, marks every row failed, and still closes remaining snapshots.
func TestAcceptDraftsPreservesSecondaryClosePanic(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			tok := newTestTokenizer(t, []int32{7})
			tr := &snapshotTracker{}
			mkRow := func(throw bool) *trackedTestCache {
				fc := &fakeRewindableCache{tracker: tr}
				fc.feed([]int32{9})
				c := &trackedTestCache{Cache: fc}
				if throw {
					c.closePanicOnTake = "snapshot close failed"
				}
				return c
			}
			row0a, row0b, row1a, row1b := mkRow(true), mkRow(false), mkRow(false), mkRow(false)
			m := &panicAcceptDraftsModel{
				fakeMTPModel: fakeMTPModel{tok: tok},
				onForward: func() {
					for _, c := range []*trackedTestCache{row0a, row0b, row1a, row1b} {
						c.Cache.(*fakeRewindableCache).feed([]int32{1, 2, 3})
					}
				},
			}
			r := &Runner{Model: m, Tokenizer: tok, Sampler: sampler.New(4096)}
			defer r.Sampler.Free()
			positions := []int{1, 1}
			drafts := []int32{2, 3}
			rounds := make([]draftRound, 2)
			rowTargets := [][]cache.Cache{{row0a, row0b}, {row1a, row1b}}
			for i := range rounds {
				r.Sampler.Add(i, sampler.Options{Temperature: 0}, nil)
				rounds[i] = draftRound{
					s: &speculationSession{
						spec:    &speculation{r: r, slotID: i, targets: rowTargets[i], deferRollbacks: true},
						drafter: nopDrafter{},
					},
					position:   &positions[i],
					current:    sampler.Result{Token: mlx.FromValues([]int32{1}, 1)},
					candidates: &draftCandidates{tokens: mlx.FromValues(drafts, 1, len(drafts)), dist: r.Sampler.Distribution(i, oneHotLogits(drafts), nil)},
				}
			}
			var failure any
			func() {
				defer func() { failure = recover() }()
				r.acceptDrafts(rounds)
			}()
			if failure != "forward failed" {
				t.Fatalf("panic = %v, want original forward failure", failure)
			}
			for i, round := range rounds {
				if !round.s.failedVerification || round.s.pendingRollback != nil {
					t.Fatalf("row %d: (%v, %+v), want failedVerification=true and pendingRollback=nil", i, round.s.failedVerification, round.s.pendingRollback)
				}
			}
			for _, c := range []*trackedTestCache{row0a, row0b, row1a, row1b} {
				if len(c.snaps) != 2 {
					t.Fatalf("captured %d snapshots, want 2", len(c.snaps))
				}
				for j, s := range c.snaps {
					if s.closes != 1 {
						t.Fatalf("snapshot %d closeCount = %d, want 1", j, s.closes)
					}
				}
				if rem := c.Cache.TakeSnapshots(); len(rem) != 0 {
					t.Fatalf("retained %d remaining snapshots", len(rem))
				}
			}
		})
	})
}

// Verify panic unwinding after replay.Resolve in a shared verification round
// preserves the original panic rather than rolling back already-resolved caches.
func TestAcceptDraftsPreservesPanicAfterReplayResolve(t *testing.T) {
	for _, deferRollbacks := range []bool{false, true} {
		for _, panicRow := range []int{0, 1} {
			mlxtest.RunSubtest(t, fmt.Sprintf("deferRollbacks=%v/panicRow=%d", deferRollbacks, panicRow), func(t *mlxtest.T) {
				mlx.Scoped(func() {
					tok := newTestTokenizer(t, []int32{7})
					m := &collectiveRecurrentModel{
						fakeMTPModel: fakeMTPModel{tok: tok, predict: map[int32]int32{1: 2, 2: 3, 3: 4, 4: 5}},
						conv:         collectiveConv(),
					}
					r := &Runner{Model: m, Tokenizer: tok, Sampler: sampler.New(4096)}
					defer r.Sampler.Free()
					rounds := make([]draftRound, 2)
					positions := []int{0, 0}
					for i := range rounds {
						cs := m.NewCaches()
						defer cs[0].Free()
						r.Sampler.Add(i, sampler.Options{Temperature: 0}, nil)
						var d draftSession = nopDrafter{}
						if i == panicRow {
							d = panicCommittedDrafter{}
						}
						drafts := []int32{2, 3, 4}
						rounds[i] = draftRound{
							s:          &speculationSession{spec: &speculation{r: r, slotID: i, targets: cs, deferRollbacks: deferRollbacks}, drafter: d},
							position:   &positions[i],
							current:    sampler.Result{Token: mlx.FromValues([]int32{1}, 1)},
							candidates: &draftCandidates{tokens: mlx.FromValues(drafts, 1, len(drafts)), dist: r.Sampler.Distribution(i, oneHotLogits(drafts), nil)},
						}
					}
					var failure any
					func() {
						defer func() { failure = recover() }()
						r.acceptDrafts(rounds)
					}()
					if m.deferredWrites != 1 {
						t.Fatalf("deferredWrites = %d, want 1", m.deferredWrites)
					}
					if failure != "drafter commit failed" {
						t.Fatalf("panic = %v, want original drafter commit failure", failure)
					}
					for i, round := range rounds {
						if !round.s.failedVerification {
							t.Fatalf("row %d: failedVerification = false, want true", i)
						}
						if round.s.pendingRollback != nil {
							t.Fatalf("row %d: pendingRollback = %+v, want nil after panic", i, round.s.pendingRollback)
						}
						var cleanupPanic any
						func() {
							defer func() { cleanupPanic = recover() }()
							round.s.drainRollback()
						}()
						if cleanupPanic != nil {
							t.Fatalf("row %d: drainRollback panicked after failed round: %v", i, cleanupPanic)
						}
						if snaps := round.s.spec.targets[0].TakeSnapshots(); len(snaps) != 0 {
							t.Fatalf("row %d: retained %d snapshot slots after panic", i, len(snaps))
						}
					}
				})
			})
		}
	}
}

// Verify a failed restore or throwing snapshot close inside commitSpeculation and
// drainRollback closes every taken handle once and discards later caches cleanly.
func TestCommitSpeculationPreservesRestorePanicAndClosesSnapshots(t *testing.T) {
	for _, viaDrain := range []bool{false, true} {
		mlxtest.RunSubtest(t, fmt.Sprintf("viaDrain=%v", viaDrain), func(t *mlxtest.T) {
			tr := &snapshotTracker{}
			fc0 := &fakeRewindableCache{tracker: tr}
			fc1 := &fakeRewindableCache{tracker: tr}
			c0 := &trackedTestCache{Cache: fc0, restorePanic: "restore boom", closePanicOnTake: "close boom"}
			c1 := &trackedTestCache{Cache: fc1}
			scheduleSpeculation([]cache.Cache{c0, c1}, 1, 2)
			fc0.feed([]int32{1, 2, 3})
			fc1.feed([]int32{1, 2, 3})
			// Force live rewind Restore(nil, 1) to miss on fc0 by truncating live tokens to 0.
			fc0.tokens = nil

			var failure any
			sess := &speculationSession{
				spec:            &speculation{targets: []cache.Cache{c0, c1}, deferRollbacks: viaDrain},
				pendingRollback: &rollbackPlan{caches: []cache.Cache{c0, c1}, accepted: 0, draftCount: 2, before: 1},
			}
			func() {
				defer func() { failure = recover() }()
				if viaDrain {
					sess.drainRollback()
				} else {
					commitSpeculation([]cache.Cache{c0, c1}, 0, 2, 1)
				}
			}()
			if failure != "restore boom" {
				t.Fatalf("panic = %v, want original restore failure", failure)
			}
			if sess.pendingRollback != nil && viaDrain {
				t.Fatal("pendingRollback remained non-nil after drainRollback")
			}
			if len(tr.all) != 4 {
				t.Fatalf("tracked fake snapshots = %d, want 4", len(tr.all))
			}
			for i, s := range tr.all {
				if s.closeCount != 1 {
					t.Fatalf("fake snapshot %d closeCount = %d, want 1", i, s.closeCount)
				}
			}
			for i, s := range c0.snaps {
				if s.closes != 1 {
					t.Fatalf("c0 wrapped snapshot %d closes = %d, want 1", i, s.closes)
				}
			}
			for i, s := range c1.snaps {
				if s.closes != 1 {
					t.Fatalf("c1 wrapped snapshot %d closes = %d, want 1", i, s.closes)
				}
			}
			if rem := fc1.TakeSnapshots(); len(rem) != 0 {
				t.Fatalf("c1 retained %d unconsumed snapshots", len(rem))
			}
		})
	}
}

// Verify closing all captured snapshots on full acceptance still closes sibling
// handles and subsequent caches when an earlier snapshot close panics.
func TestCommitSpeculationFullAcceptanceClosesRemainingSnapshots(t *testing.T) {
	for _, viaDrain := range []bool{false, true} {
		mlxtest.RunSubtest(t, fmt.Sprintf("viaDrain=%v", viaDrain), func(t *mlxtest.T) {
			tr := &snapshotTracker{}
			fc0 := &fakeRewindableCache{tracker: tr}
			fc1 := &fakeRewindableCache{tracker: tr}
			c0 := &trackedTestCache{Cache: fc0, closePanicOnTake: "close boom"}
			c1 := &trackedTestCache{Cache: fc1}
			scheduleSpeculation([]cache.Cache{c0, c1}, 1, 2)
			fc0.feed([]int32{1, 2, 3})
			fc1.feed([]int32{1, 2, 3})

			var failure any
			sess := &speculationSession{
				spec:            &speculation{targets: []cache.Cache{c0, c1}, deferRollbacks: viaDrain},
				pendingRollback: &rollbackPlan{caches: []cache.Cache{c0, c1}, accepted: 2, draftCount: 2, before: 1},
			}
			func() {
				defer func() { failure = recover() }()
				if viaDrain {
					sess.drainRollback()
				} else {
					commitSpeculation([]cache.Cache{c0, c1}, 2, 2, 1)
				}
			}()
			if failure != "close boom" {
				t.Fatalf("panic = %v, want close boom", failure)
			}
			if viaDrain && sess.pendingRollback != nil {
				t.Fatal("pendingRollback remained non-nil after drainRollback")
			}
			if len(tr.all) != 4 {
				t.Fatalf("tracked fake snapshots = %d, want 4", len(tr.all))
			}
			for i, s := range tr.all {
				if s.closeCount != 1 {
					t.Fatalf("fake snapshot %d closeCount = %d, want 1", i, s.closeCount)
				}
			}
			for i, s := range c0.snaps {
				if s.closes != 1 {
					t.Fatalf("c0 wrapped snapshot %d closes = %d, want 1", i, s.closes)
				}
			}
			for i, s := range c1.snaps {
				if s.closes != 1 {
					t.Fatalf("c1 wrapped snapshot %d closes = %d, want 1", i, s.closes)
				}
			}
			if rem := fc1.TakeSnapshots(); len(rem) != 0 {
				t.Fatalf("c1 retained %d unconsumed snapshots", len(rem))
			}
		})
	}
}

// Verify partial snapshot scheduling cleans up newly scheduled caches without
// disturbing unrelated schedules or unvisited DFlash sessions.
func TestPartialSchedulePreservesUnrelatedSchedule(t *testing.T) {
	mlxtest.RunSubtest(t, "scheduleSpeculation", func(t *mlxtest.T) {
		mlx.Scoped(func() {
			tr := &snapshotTracker{}
			fc0 := &fakeRewindableCache{tracker: tr}
			// Pre-schedule pre with an existing captured snapshot, which causes
			// PrepareSnapshots([1, 2]) to reject it.
			pre := cache.NewKVCache()
			defer pre.Free()
			zero := mlx.Zeros(mlx.DTypeFloat32, 1, 1, 2, 1)
			pre.PrepareSnapshots([]int{1})
			pre.Update(nil, zero, zero)

			var failure any
			func() {
				defer func() { failure = recover() }()
				scheduleSpeculation([]cache.Cache{fc0, pre}, 1, 2)
			}()
			if !strings.Contains(fmt.Sprint(failure), "previous schedule not drained") {
				t.Fatalf("panic = %v, want previous schedule conflict", failure)
			}
			if snaps := fc0.TakeSnapshots(); len(snaps) != 0 {
				t.Fatalf("fc0 retained %d partially scheduled snapshots", len(snaps))
			}
			// The pre-existing schedule on pre must remain intact and closable.
			preSnaps := pre.TakeSnapshots()
			if len(preSnaps) != 1 || preSnaps[0] == nil {
				t.Fatalf("unrelated pre-existing schedule was lost: %+v", preSnaps)
			}
			preSnaps[0].Close()
		})
	})

	mlxtest.RunSubtest(t, "dflashBatchMidPrepare", func(t *mlxtest.T) {
		mlx.Scoped(func() {
			sessions := make([]*dflashDraftSession, 3)
			currents := make([]*mlx.Array, 3)
			draft := &panicBatchScheduleBlockDraft{
				panicBlockDraft: &panicBlockDraft{&fakeBlockDraft{blockSize: 4, maskToken: 6}},
				failRow:         1,
			}
			tok := newTestTokenizer(t, []int32{7})
			r := &Runner{Model: &fakeMTPModel{tok: tok}, Tokenizer: tok, Sampler: sampler.New(4096), cache: &prefixCache{}}
			defer r.Sampler.Free()
			var cleanupKVs []cache.Cache
			defer func() {
				for _, c := range cleanupKVs {
					c.Free()
				}
			}()
			for i := range sessions {
				r.Sampler.Add(i, sampler.Options{}, nil)
				kvs := draft.NewCaches()
				cleanupKVs = append(cleanupKVs, kvs...)
				s := &speculation{r: r, slotID: i, draft: draft, draftKV: kvs, depth: newDepthController()}
				sessions[i] = newDFlashDrafter(s, draft).open(nil).(*dflashDraftSession)
				sessions[i].committed(mlx.FromValues([]int32{1}, 1, 1), oneHotLogits([]int32{1}), 0, nil)
				currents[i] = mlx.FromValues([]int32{int32(i + 1)}, 1)
			}
			// Give unvisited row 2 a prior outstanding block cleanly using fakeBlockDraft.
			sessions[2].propose(currents[2], 3)
			if !sessions[2].blockOutstanding {
				t.Fatal("row 2 setup did not leave blockOutstanding=true")
			}
			sessions[2].committed(mlx.FromValues([]int32{2}, 1, 1), oneHotLogits([]int32{2}), 1, nil)

			var failure any
			func() {
				defer func() { failure = recover() }()
				proposeDFlashBatch(sessions, currents, 3, 3)
			}()
			if !strings.Contains(fmt.Sprint(failure), "previous schedule not drained") {
				t.Fatalf("panic = %v, want previous schedule conflict on row 1", failure)
			}
			if sessions[0].blockOutstanding {
				t.Fatal("visited row 0 kept blockOutstanding=true after panic")
			}
			for i, c := range sessions[0].drafter.spec.draftKV {
				if snaps := c.TakeSnapshots(); len(snaps) != 0 {
					t.Fatalf("row 0 draftKV[%d] retained %d snapshots", i, len(snaps))
				}
			}
			if sessions[1].blockOutstanding {
				t.Fatal("partially prepared row 1 set blockOutstanding=true")
			}
			if snaps := sessions[1].drafter.spec.draftKV[0].TakeSnapshots(); len(snaps) != 0 {
				t.Fatalf("row 1 draftKV[0] retained %d partially scheduled snapshots", len(snaps))
			}
			conflictSnaps := sessions[1].drafter.spec.draftKV[1].TakeSnapshots()
			if len(conflictSnaps) != 1 || conflictSnaps[0] == nil {
				t.Fatalf("row 1 draftKV[1] conflict schedule len = %d, want 1", len(conflictSnaps))
			}
			conflictSnaps[0].Close()
			if !sessions[2].blockOutstanding {
				t.Fatal("unvisited row 2 lost its pre-existing blockOutstanding")
			}
			sessions[2].flush()
			if sessions[2].blockOutstanding {
				t.Fatal("row 2 flush did not drain its block")
			}
			if got := sessions[2].ctxOffset; got != 2 {
				t.Fatalf("row 2 ctxOffset after flush = %d, want 2", got)
			}
		})
	})
}

// Verify panic unwinding during DFlash proposal forwards clears blockOutstanding
// and drains draftKV snapshots so deferred close does not overwrite the panic.
func TestDFlashProposePreservesPanic(t *testing.T) {
	newSession := func(t *mlxtest.T, slot int, draft model.BlockDraft, draftKV []cache.Cache) (*Runner, *dflashDraftSession) {
		t.Helper()
		tok := newTestTokenizer(t, []int32{7})
		r := &Runner{Model: &fakeMTPModel{tok: tok}, Tokenizer: tok, Sampler: sampler.New(4096), cache: &prefixCache{}}
		r.Sampler.Add(slot, sampler.Options{}, nil)
		s := &speculation{r: r, slotID: slot, draft: draft, draftKV: draftKV, depth: newDepthController()}
		sess := newDFlashDrafter(s, draft).open(nil).(*dflashDraftSession)
		sess.committed(mlx.FromValues([]int32{1}, 1, 1), oneHotLogits([]int32{1}), 0, nil)
		return r, sess
	}

	mlxtest.RunSubtest(t, "single", func(t *mlxtest.T) {
		mlx.DefaultStream().Synchronize()
		baseline := mlx.LiveArrays()
		func() {
			draftKV := []cache.Cache{cache.NewKVCache(), cache.NewKVCache()}
			for _, c := range draftKV {
				defer c.Free()
			}
			draft := &panicBlockDraft{&fakeBlockDraft{blockSize: 4, maskToken: 6, draftCaches: draftKV}}
			var r *Runner
			var sess *dflashDraftSession
			var failure any
			mlx.Scoped(func() {
				r, sess = newSession(t, pipelineSlot, draft, draftKV)
				defer r.Sampler.Free()
				defer func() { failure = recover() }()
				defer sess.close()
				sess.propose(mlx.FromValues([]int32{1}, 1), 3)
			})
			if failure != "draft forward failed" {
				t.Fatalf("panic = %v, want original draft forward failure", failure)
			}
			if sess.blockOutstanding {
				t.Fatal("blockOutstanding = true, want false after panic")
			}
			for i, c := range draftKV {
				if snaps := c.TakeSnapshots(); len(snaps) != 0 {
					t.Fatalf("draftKV[%d] retained %d snapshot slots after panic", i, len(snaps))
				}
			}
		}()
		mlx.DefaultStream().Synchronize()
		if leaked := mlx.LiveArrays() - baseline; leaked != 0 {
			t.Fatalf("live MLX arrays changed by %d after single DFlash panic", leaked)
		}
	})

	mlxtest.RunSubtest(t, "batch", func(t *mlxtest.T) {
		mlx.DefaultStream().Synchronize()
		baseline := mlx.LiveArrays()
		func() {
			sessions := make([]*dflashDraftSession, 2)
			currents := make([]*mlx.Array, 2)
			draftKVs := make([][]cache.Cache, 2)
			for i := range draftKVs {
				draftKVs[i] = []cache.Cache{cache.NewKVCache(), cache.NewKVCache()}
				for _, c := range draftKVs[i] {
					defer c.Free()
				}
			}
			draft := &panicBatchBlockDraft{&panicBlockDraft{&fakeBlockDraft{blockSize: 4, maskToken: 6}}}
			var runners []*Runner
			var failure any
			mlx.Scoped(func() {
				for i := range sessions {
					var r *Runner
					r, sessions[i] = newSession(t, i, draft, draftKVs[i])
					runners = append(runners, r)
					currents[i] = mlx.FromValues([]int32{int32(i + 1)}, 1)
				}
				defer func() {
					for _, r := range runners {
						r.Sampler.Free()
					}
				}()
				defer func() { failure = recover() }()
				for _, s := range sessions {
					defer s.close()
				}
				proposeDFlashBatch(sessions, currents, 3, 3)
			})
			if failure != "draft forward failed" {
				t.Fatalf("panic = %v, want original draft forward failure", failure)
			}
			for i, s := range sessions {
				if s.blockOutstanding {
					t.Fatalf("session %d: blockOutstanding = true, want false after panic", i)
				}
				for j, c := range draftKVs[i] {
					if snaps := c.TakeSnapshots(); len(snaps) != 0 {
						t.Fatalf("session %d draftKV[%d] retained %d snapshot slots after panic", i, j, len(snaps))
					}
				}
			}
		}()
		mlx.DefaultStream().Synchronize()
		if leaked := mlx.LiveArrays() - baseline; leaked != 0 {
			t.Fatalf("live MLX arrays changed by %d after batched DFlash panic", leaked)
		}
	})
}

// Verify normal non-panic grammar errors in shared deferred rounds mark
// failedVerification, queue a deferred rollback cleanly, physically rewind KV
// on drain, and isolate healthy rows.
func TestAcceptDraftBatchGrammarFailureDeferredRollback(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			tok := newTestTokenizer(t, []int32{7})
			rec := &collectiveRecurrentModel{
				fakeMTPModel: fakeMTPModel{tok: tok, predict: map[int32]int32{1: 2, 2: 3, 3: 4, 4: 5}},
				conv:         collectiveConv(),
			}
			m := &collectiveHybridModel{rec}
			r := &Runner{Model: m, Tokenizer: tok, Sampler: sampler.New(4096)}
			defer r.Sampler.Free()
			engine, g := testDigitGrammar(t, `{"type":"string"}`)
			r.grammarEngine = engine
			rounds := make([]draftRound, 2)
			positions := []int{0, 0}
			for i := range rounds {
				cs := m.NewCaches()
				for _, c := range cs {
					defer c.Free()
				}
				r.Sampler.Add(i, sampler.Options{Temperature: 0}, nil)
				drafts := []int32{2, 3, 4}
				rounds[i] = draftRound{
					s:          &speculationSession{spec: &speculation{r: r, slotID: i, targets: cs, deferRollbacks: true}, drafter: nopDrafter{}},
					position:   &positions[i],
					current:    sampler.Result{Token: mlx.FromValues([]int32{1}, 1)},
					candidates: &draftCandidates{tokens: mlx.FromValues(drafts, 1, 3), dist: r.Sampler.Distribution(i, oneHotLogits(drafts), nil)},
				}
			}
			rounds[0].grammar = g
			out := r.acceptDrafts(rounds)
			if rec.deferredWrites != 1 {
				t.Fatalf("deferredWrites = %d, want 1", rec.deferredWrites)
			}
			if !rounds[0].s.failedVerification || rounds[1].s.failedVerification {
				t.Fatal("failed verification was not isolated to the rejected row")
			}
			if out[0].err == nil || !strings.Contains(out[0].err.Error(), "token mask rejects every vocabulary token") || len(out[0].results) != 0 || positions[0] != 0 {
				t.Fatalf("failed row: %+v position %d", out[0], positions[0])
			}
			plan0 := rounds[0].s.pendingRollback
			if plan0 == nil || plan0.accepted != 0 || plan0.draftCount != 3 || plan0.before != 1 {
				t.Fatalf("failed row pendingRollback = %+v, want accepted=0 draftCount=3 before=1", plan0)
			}
			// Before drain, KV still reflects the 4 speculative tokens; drain physically rewinds to 1.
			if got := rounds[0].s.spec.targets[1].Offset(); got != 4 {
				t.Fatalf("failed row KV offset before drain = %d, want 4", got)
			}
			rounds[0].s.drainRollback()
			if rounds[0].s.pendingRollback != nil {
				t.Fatal("failed row pendingRollback remained set after drain")
			}
			if rounds[0].s.spec.targets[0].Offset() != 1 || rounds[0].s.spec.targets[1].Offset() != 1 {
				t.Fatalf("failed row offsets = (%d, %d), want (1, 1) after drainRollback",
					rounds[0].s.spec.targets[0].Offset(), rounds[0].s.spec.targets[1].Offset())
			}
			if out[1].err != nil || !slices.Equal(resultIDs(out[1].results), []int32{2, 3, 4, 5}) || positions[1] != 4 {
				t.Fatalf("healthy row: %+v position %d", out[1], positions[1])
			}
			rounds[1].s.drainRollback()
			if rounds[1].s.pendingRollback != nil {
				t.Fatal("healthy row pendingRollback remained set after drain")
			}
			if rounds[1].s.spec.targets[0].Offset() != 4 || rounds[1].s.spec.targets[1].Offset() != 4 {
				t.Fatalf("healthy row offsets = (%d, %d), want (4, 4) after drainRollback",
					rounds[1].s.spec.targets[0].Offset(), rounds[1].s.spec.targets[1].Offset())
			}
			for i, round := range rounds {
				for l, c := range round.s.spec.targets {
					if snapshots := c.TakeSnapshots(); len(snapshots) != 0 {
						for _, snapshot := range snapshots {
							if snapshot != nil {
								snapshot.Close()
							}
						}
						t.Errorf("row %d layer %d left %d snapshot slots", i, l, len(snapshots))
					}
				}
			}
		})
	})
}
