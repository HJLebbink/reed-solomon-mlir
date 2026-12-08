//go:build race

package reedsolomon

// raceDetectorOn says that this build of the tests runs under the race detector, which drops the values
// a [sync.Pool] holds instead of keeping them for the next call. A test that counts what one call
// allocates cannot hold to its number here.
const raceDetectorOn = true
