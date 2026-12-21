"""Reuse successful package tests on PRs, including the one-shot benchmarks."""

import collections
import hashlib
import json
import os
from pathlib import Path
import subprocess


def digest(paths):
    result = hashlib.sha256()
    for path in sorted(paths):
        result.update(path.as_posix().encode() + b'\0')
        result.update(hashlib.sha256(path.read_bytes()).digest())
    return result.digest()


def package_keys(flags):
    # go list -test includes a synthetic test main with the transitive
    # dependencies of both internal and external tests. Fold all variants
    # into their source directory, including packages with no tests to vet.
    fmt = '{{.ImportPath}}\t{{.Dir}}\t{{join .Deps "|"}}\t{{join .EmbedFiles "|"}}'
    listing = subprocess.check_output(
        ['go', 'list', *flags, '-test', '-f', fmt, './...'], encoding='utf-8'
    )
    packages = {}
    deps = collections.defaultdict(set)
    embedded = collections.defaultdict(set)
    for line in listing.splitlines():
        name, directory, imports, assets = line.split('\t')
        directory = Path(directory).relative_to(Path.cwd())
        packages[name] = directory
        deps[directory].update(imports.split('|'))
        if assets:
            embedded[directory].update(directory / asset for asset in assets.split('|'))
    if not packages:
        raise RuntimeError('go list returned no packages')

    # Fixtures can be opened across package boundaries. Treat non-Go files
    # (including module pins, native headers and the workflow) as shared.
    tracked = subprocess.check_output(
        ['git', 'ls-files', '-z', '--', ':!*.go', ':!docs/**', ':!README.md']
    )
    common = hashlib.sha256(digest(Path(os.fsdecode(p)) for p in tracked.split(b'\0') if p))
    common.update(subprocess.check_output([
        'go', 'env', 'GOVERSION', 'GOOS', 'GOARCH', 'GOEXPERIMENT', 'GOFLAGS',
        'CGO_ENABLED', 'CC', 'CXX', 'CGO_CFLAGS', 'CGO_LDFLAGS',
    ]))
    common.update(json.dumps([flags, os.getenv('ImageOS'), os.getenv('ImageVersion')]).encode())

    sources = {}
    tests = {}
    for directory in deps:
        files = set(directory.glob('*.go'))
        test_files = {path for path in files if path.name.endswith('_test.go')}
        tests[directory] = digest(test_files)
        sources[directory] = digest((files - test_files) | embedded[directory])

    keys = {}
    for directory, imports in deps.items():
        key = common.copy()
        key.update(directory.as_posix().encode() + b'\0')
        key.update(tests[directory])
        local = {packages[name] for name in imports if name in packages}
        for dep in sorted(local | {directory}):
            key.update(sources[dep])
        keys[directory.as_posix()] = key.hexdigest()
    return keys


def main():
    flags = ['-race'] if os.environ['RACE'] == 'true' else []
    keys = package_keys(flags)
    manifest = Path(os.environ['RUNNER_TEMP']) / 'go-passed.json'
    previous = {}
    if os.environ['GITHUB_EVENT_NAME'] == 'pull_request' and manifest.is_file():
        previous = json.loads(manifest.read_text())

    run = int(os.environ['GITHUB_RUN_ID'])
    passed = {}
    pending = []
    reused = collections.Counter()
    for package, key in keys.items():
        if key in previous:
            origin = int(previous[key])
            reused[origin] += 1
            passed[key] = origin
        else:
            pending.append('./' + package)
            passed[key] = run

    for origin, count in reused.items():
        print(f"Reusing {count} packages from {os.environ['GITHUB_SERVER_URL']}/"
              f"{os.environ['GITHUB_REPOSITORY']}/actions/runs/{origin}")
    print(f'Running {len(pending)} of {len(keys)} Go packages (including vet-only packages)', flush=True)
    if pending:
        # Passing the benchmark flags to the binaries keeps packages parallel.
        args = [] if flags else ['-args', '-test.bench=.', '-test.benchtime=1x']
        targets = pending if reused else ['./...']
        result = subprocess.run(['go', 'test', '-count=1', *flags, *targets, *args])
        if result.returncode:
            raise SystemExit(result.returncode)
    manifest.write_text(json.dumps(passed))


if __name__ == '__main__':
    main()
