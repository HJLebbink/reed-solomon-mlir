//go:build !race

package reedsolomon

// raceDetectorOn says that this build of the tests runs without the race detector, so a [sync.Pool] keeps
// what a call hands back to it and a test may count the allocations of one call.
const raceDetectorOn = false
