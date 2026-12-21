//go:build !windows

package llm

import "os"

// Truncating a new file already leaves a hole on Unix.
func markModelFileSparse(*os.File) {}
