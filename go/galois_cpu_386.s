//go:build !appengine && !noasm && !nogen && !nopshufb && gc

#include "textflag.h"

// func cpuID(leaf, sub uint32) (eax, ebx, ecx, edx uint32)
//
// The function leaves no register the caller keeps and touches no byte of the stack beside its own
// arguments and results. The function therefore needs no frame and no stack bound check. CPUID writes
// AX, BX, CX and DX, the four registers of the answer.
TEXT ·cpuID(SB), NOSPLIT|NOFRAME, $0-24
	MOVL	leaf+0(FP), AX
	MOVL	sub+4(FP), CX
	CPUID
	MOVL	AX, eax+8(FP)
	MOVL	BX, ebx+12(FP)
	MOVL	CX, ecx+16(FP)
	MOVL	DX, edx+20(FP)
	RET
