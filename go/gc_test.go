package reedsolomon

import "runtime/debug"

// These tests allocate much and keep little. With the default setting, they would spend most of their time in the
// garbage collector.
func init() { debug.SetGCPercent(800) }
