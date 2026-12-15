//go:build !race

package reedsolomon

// raceDetectorOn says that this build of the tests runs without the race detector. Without the
// detector, a [sync.Pool] keeps what a call hands back to it, so a test may count the allocations
// of one call.
const raceDetectorOn = false
