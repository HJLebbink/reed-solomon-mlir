package reedsolomon

import "runtime/debug"

// The tests hold few bytes at a time and allocate many, so a small heap would be collected all the time.
func init() { debug.SetGCPercent(800) }
