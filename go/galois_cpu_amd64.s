//go:build !appengine && !noasm && !nogen && !nopshufb && gc

#include "textflag.h"

// func cpuID(leaf, sub uint32) (eax, ebx, ecx, edx uint32)
//
// The function touches no register the caller keeps and no byte of the stack. The function therefore
// needs no frame and no stack bound check.
TEXT ·cpuID(SB), NOSPLIT|NOFRAME, $0-24
	MOVL	leaf+0(FP), AX
	MOVL	sub+4(FP), CX
	CPUID
	MOVL	AX, eax+8(FP)
	MOVL	BX, ebx+12(FP)
	MOVL	CX, ecx+16(FP)
	MOVL	DX, edx+20(FP)
	RET

// func readXCR0(index uint32) (low, high uint32)
//
// The caller runs the instruction only where CPUID reported OSXSAVE, which is what makes XGETBV
// safe to execute. The two results begin 8 bytes into the argument frame, because the frame starts
// the results on a doubleword boundary.
TEXT ·readXCR0(SB), NOSPLIT|NOFRAME, $0-16
	MOVL	index+0(FP), CX
	XGETBV
	MOVL	AX, low+8(FP)
	MOVL	DX, high+12(FP)
	RET
