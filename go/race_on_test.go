//go:build race

package reedsolomon

// raceDetectorOn is true under the race detector, which empties every [sync.Pool]. A test that counts allocations skips
// it.
const raceDetectorOn = true
