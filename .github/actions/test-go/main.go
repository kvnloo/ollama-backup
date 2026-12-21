// Run Go tests and one-shot benchmarks, reusing passing packages on PRs.
package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"hash"
	"log"
	"maps"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
)

func check(err error) {
	if err != nil {
		log.Fatal(err)
	}
}

func output(name string, args ...string) []byte {
	cmd := exec.Command(name, args...)
	cmd.Stderr = os.Stderr
	data, err := cmd.Output()
	check(err)
	return data
}

func addFile(h hash.Hash, path string) {
	data, err := os.ReadFile(path)
	check(err)
	fmt.Fprintf(h, "%s\x00%x", filepath.ToSlash(path), sha256.Sum256(data))
}

func packageKeys(flags []string) map[string]string {
	// The synthetic test main includes transitive dependencies of internal
	// and external tests. Group all variants by their source directory.
	args := append([]string{"list", "-test", "-json=ImportPath,Dir,Deps,EmbedFiles"}, flags...)
	list := json.NewDecoder(bytes.NewReader(output("go", append(args, "./...")...)))
	root, err := os.Getwd()
	check(err)
	dirs := make(map[string]string)
	deps := make(map[string][]string)
	embeds := make(map[string][]string)
	for list.More() {
		var p struct {
			ImportPath, Dir  string
			Deps, EmbedFiles []string
		}
		check(list.Decode(&p))
		dir, err := filepath.Rel(root, p.Dir)
		check(err)
		dirs[p.ImportPath] = dir
		deps[dir] = append(deps[dir], p.Deps...)
		embeds[dir] = append(embeds[dir], p.EmbedFiles...)
	}
	if len(deps) == 0 {
		log.Fatal("go list returned no packages")
	}

	// Tests can open fixtures outside their own package. Share those inputs,
	// module pins, native files and CI code across all package keys.
	common := sha256.New()
	common.Write(output("go", "env", "GOVERSION", "GOOS", "GOARCH", "GOEXPERIMENT", "GOFLAGS",
		"CGO_ENABLED", "CC", "CXX", "CGO_CFLAGS", "CGO_LDFLAGS"))
	fmt.Fprintln(common, flags, os.Getenv("ImageOS"), os.Getenv("ImageVersion"))
	tracked := output("git", "ls-files", "-z", "--", ":!docs/**", ":!README.md")
	for path := range strings.SplitSeq(string(tracked), "\x00") {
		if path == "" || strings.HasSuffix(path, ".go") && !strings.HasPrefix(path, ".github/") {
			continue
		}
		addFile(common, path)
	}

	// A test edit only affects its own package. Source and generated embeds
	// also affect packages importing it, including through test-only imports.
	sources := make(map[string][]byte)
	tests := make(map[string][]byte)
	for dir, assets := range embeds {
		src, test := sha256.New(), sha256.New()
		files, err := filepath.Glob(filepath.Join(dir, "*.go"))
		check(err)
		for _, file := range files {
			if strings.HasSuffix(file, "_test.go") {
				addFile(test, file)
			} else {
				addFile(src, file)
			}
		}
		slices.Sort(assets)
		for _, file := range slices.Compact(assets) {
			addFile(src, filepath.Join(dir, file))
		}
		sources[dir], tests[dir] = src.Sum(nil), test.Sum(nil)
	}

	keys := make(map[string]string)
	for dir, imports := range deps {
		local := map[string]bool{dir: true}
		for _, name := range imports {
			name, _, _ = strings.Cut(name, " [")
			if dep, ok := dirs[name]; ok {
				local[dep] = true
			}
		}
		key := sha256.New()
		key.Write(common.Sum(nil))
		fmt.Fprint(key, dir, "\x00")
		key.Write(tests[dir])
		for _, dep := range slices.Sorted(maps.Keys(local)) {
			key.Write(sources[dep])
		}
		keys[dir] = fmt.Sprintf("%x", key.Sum(nil))
	}
	return keys
}

func main() {
	var flags []string
	if os.Getenv("RACE") == "true" {
		flags = []string{"-race"}
	}
	keys := packageKeys(flags)
	manifest := filepath.Join(os.Getenv("RUNNER_TEMP"), "go-passed.json")
	var previous map[string]int64
	if os.Getenv("GITHUB_EVENT_NAME") == "pull_request" {
		data, err := os.ReadFile(manifest)
		if !os.IsNotExist(err) {
			check(err)
			check(json.Unmarshal(data, &previous))
		}
	}

	run, err := strconv.ParseInt(os.Getenv("GITHUB_RUN_ID"), 10, 64)
	check(err)
	passed := make(map[string]int64)
	reused := make(map[int64]int)
	var pending []string
	for _, dir := range slices.Sorted(maps.Keys(keys)) {
		key := keys[dir]
		if origin := previous[key]; origin > 0 {
			reused[origin]++
			passed[key] = origin
		} else {
			pending = append(pending, "./"+filepath.ToSlash(dir))
			passed[key] = run
		}
	}
	for origin, count := range reused {
		fmt.Printf("Reusing %d packages from %s/%s/actions/runs/%d\n", count,
			os.Getenv("GITHUB_SERVER_URL"), os.Getenv("GITHUB_REPOSITORY"), origin)
	}
	fmt.Printf("Running %d of %d Go packages (including vet-only packages)\n", len(pending), len(keys))
	if len(pending) > 0 {
		if len(reused) == 0 {
			pending = []string{"./..."}
		}
		args := slices.Concat([]string{"test", "-count=1"}, flags, pending)
		if len(flags) == 0 {
			// Passing benchmark flags to the binaries keeps packages parallel.
			args = append(args, "-args", "-test.bench=.", "-test.benchtime=1x")
		}
		cmd := exec.Command("go", args...)
		cmd.Stdout, cmd.Stderr = os.Stdout, os.Stderr
		check(cmd.Run())
	}
	data, err := json.Marshal(passed)
	check(err)
	check(os.WriteFile(manifest, data, 0o600))
}
