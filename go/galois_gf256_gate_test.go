package reedsolomon

// The invariant this file guards: a kernel that a dispatch table of amd64 names runs only instructions
// whose CPU features the gate of that table checks. The gate is `detectCPU` of galois_cpu_amd64.go and
// `Table::ready` of rust/reedsolomon/src/x86.rs. A CPU that passes the gate but lacks one of the
// instructions of a kernel stops the process with an illegal instruction. The instruction list of a
// table and the feature list of the gate of the table have to agree.
//
// The test reads the two sides of that agreement out of the package. The test takes the names of the
// kernels from the source text of the four tables of galois_gf256_dispatch_rows_amd64.go and of the kernel
// pair tables of galois_gf256_dispatch_small_amd64.go. The test reads the source text rather than the
// compiled form, so one run reaches the amd64 tables on every architecture. The test takes the
// instructions of a kernel from the mnemonic comments that the lowering writes beside the machine code of
// the generated assembly files. A row, a kernel pair or a masked tail has to name a kernel that one of
// those files holds. The test fails a name that no generated file holds, so the two lists cannot drift
// apart unseen.

import (
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"regexp"
	"strings"
	"testing"
)

// The CPU features the test knows a generated kernel can reach. The gate of a table answers the features
// of its kernels, and a kernel that uses a feature the gate of its table leaves out fails the test.
const (
	// featAVX2 is the 256-bit form of the vector instructions, which the two targets of that width
	// build their nibble lookups with.
	featAVX2 featureGate = 1 << iota

	// featGFNI is the affine transform of GFNI. A kernel can also reach the feature with a shift or a
	// duplication of bytes.
	featGFNI

	// featAVX512 stands for the AVX-512 triple of F, BW and VL that the gate of both wide tables checks.
	// The gate of the widest table checks AVX-512 DQ on top of the triple. The gfni512 target leaves DQ
	// open. The avx512bw target turns DQ off in its features list, which keeps the narrower table away
	// from the instructions of DQ.
	featAVX512

	// featBMI1 and featBMI2 are the two bit-manipulation sets. A scalar tail of a kernel runs them for
	// a shift or a mask that the base instruction set has no scalar form of.
	featBMI1
	featBMI2

	// featLZCNT, featPOPCNT and featMOVBE are the three single-instruction features of the scalar set.
	featLZCNT
	featPOPCNT
	featMOVBE

	// featFMA is the fused multiply-add of the vector float set and featF16C the half-precision
	// conversions of theirs. Both are named here because a kernel of an integer codec has no business
	// running either of them.
	featFMA
	featF16C
)

// featureNames is the text the failure of this test names each feature with, and the order it lists the
// features of a gate in.
var featureNames = []struct {
	feat featureGate
	text string
}{
	{featAVX2, "AVX2"},
	{featGFNI, "GFNI"},
	{featAVX512, "AVX-512 F, BW and VL"},
	{featBMI1, "BMI1"},
	{featBMI2, "BMI2"},
	{featLZCNT, "LZCNT"},
	{featPOPCNT, "POPCNT"},
	{featMOVBE, "MOVBE"},
	{featFMA, "FMA"},
	{featF16C, "F16C"},
}

// featureGate is the feature list of the gate of one dispatch table, as `detectCPU` reads it.
type featureGate uint

// named answers the text of the features of this gate, in the order of featureNames.
func (g featureGate) named() string {
	var list []string
	for _, f := range featureNames {
		if g&f.feat != 0 {
			list = append(list, f.text)
		}
	}
	return strings.Join(list, ", ")
}

// amd64Table is one dispatch table of amd64. name is the name the package gives the table, and gate is
// the feature list of the gate of the table. rows is the source of the rows, and pairs the source of the
// kernel pairs. An empty pairs names a table that holds no kernel pairs of its own.
type amd64Table struct {
	name  string
	rows  string
	pairs string
	gate  featureGate
}

// amd64Tables are the four dispatch tables of the architecture. The gate of a table is the read of CPUID
// that the table is built with. cpuFeature512Gate of galois_cpu_amd64.go gives that set for the two wide
// tables. The pairs are the kernel pair tables of galois_gf256_dispatch_small_amd64.go. The avx512bw
// table holds no pairs, because a grouped coding on such a CPU runs the pairs of the avx2 table.
var amd64Tables = []amd64Table{
	{name: "gfni512", rows: "gf256Gfni512Rows", pairs: "gf256Gfni512Small",
		gate: featAVX2 | featGFNI | featAVX512 | featBMI1 | featBMI2},
	{name: "gfni256", rows: "gf256Gfni256Rows", pairs: "gf256Gfni256Small",
		gate: featAVX2 | featGFNI},
	{name: "avx512bw", rows: "gf256Avx512BWRows",
		gate: featAVX2 | featAVX512 | featBMI1 | featBMI2},
	{name: "avx2", rows: "gf256Avx2Rows", pairs: "gf256Avx2Small",
		gate: featAVX2},
}

// amd64CodeFiles are the files of the generated amd64 machine code: the table kernels and the
// coefficient-bit kernels. A masked tail of a row of either family is in the file of that family.
var amd64CodeFiles = []string{
	"galois_gf256_amd64.s",
	"galois_gf256cbit_amd64.s",
}

// dispatchFile is the hand-written source of the four tables, and smallFile the generated source of the
// kernel pair tables that a grouped coding runs.
const (
	dispatchFile = "galois_gf256_dispatch_rows_amd64.go"
	smallFile    = "galois_gf256_dispatch_small_amd64.go"
)

// kernelField is the set of row field names that hold a kernel. pairKernelPos is the place of the two
// kernels of a kernel pair. A kernel pair keeps its kernels without field names.
var (
	kernelField   = map[string]bool{"kernel": true, "addKernel": true, "tail": true}
	pairKernelPos = []int{3, 4}
)

// The mnemonic sets of the features whose instructions are named, never inferred from an operand. The
// affine transform of GFNI is recognized by its prefix, because every one of its four instructions
// carries it.
var (
	bmi1Mnemonics = map[string]bool{
		"andn": true, "bextr": true, "blsi": true, "blsmsk": true, "blsr": true, "tzcnt": true,
	}
	bmi2Mnemonics = map[string]bool{
		"bzhi": true, "mulx": true, "pdep": true, "pext": true, "rorx": true, "sarx": true,
		"shlx": true, "shrx": true,
	}
	singleMnemonics = map[string]featureGate{
		"lzcnt": featLZCNT, "popcnt": featPOPCNT, "movbe": featMOVBE,
	}
	// evexOnlyMnemonics are instructions that exist in no encoding older than EVEX. A listing of one of
	// them names the AVX-512 feature, even where the operands name no wide register. The mask moves, the
	// ternary combine, the byte-mask conversions and the byte and dword element moves are the forms a
	// kernel of this package can reach.
	evexOnlyMnemonics = map[string]bool{
		"vpternlogd": true, "vpternlogq": true,
		"vpmovb2m": true, "vpmovm2b": true, "vpmovsxbm": true, "vpmovusxbm": true,
		"vmovdqu8": true, "vmovdqu16": true, "vmovdqu32": true, "vmovdqu64": true,
		"vmovdqa8": true, "vmovdqa16": true, "vmovdqa32": true, "vmovdqa64": true,
		"kaddb": true, "kaddd": true, "kaddq": true, "kaddw": true,
		"kandb": true, "kandd": true, "kandq": true, "kandw": true,
		"kandnb": true, "kandnd": true, "kandnq": true, "kandnw": true,
		"knotb": true, "knotd": true, "knotq": true, "knotw": true,
		"korb": true, "kord": true, "korq": true, "korw": true,
		"kxorb": true, "kxord": true, "kxorq": true, "kxorw": true,
		"kshiftrb": true, "kshiftrd": true, "kshiftrq": true, "kshiftrw": true,
		"kshiftlb": true, "kshiftld": true, "kshiftlq": true, "kshiftlw": true,
		"ktestb": true, "ktestd": true, "ktestq": true, "ktestw": true,
		"kunpcklbw": true, "kunpckhdw": true, "kmovb": true, "kmovd": true, "kmovq": true,
		"kmovw":            true,
		"vpbroadcasti32x4": true, "vpbroadcasti64x4": true, "vpbroadcastmb2q": true,
		"vpbroadcastmw2d": true, "vpconflictd": true, "vpconflictq": true,
		"vpmultishiftqb": true, "vpermb": true, "vpermi2b": true, "vpermt2b": true,
		"vpcmpub": true, "vpcmpsb": true, "vpcmpud": true, "vpcmpsd": true,
	}
	// fmaPrefixes are the leading texts of the fused multiply-add family and f16cPrefixes those of the
	// half-precision conversions of F16C.
	fmaPrefixes  = []string{"vfma", "vfms", "vfnm"}
	f16cPrefixes = []string{"vcvtph2ps", "vcvtps2ph"}
)

// The operand forms that name the AVX-512 registers: the wide vector registers, the mask registers, and
// the 16 vector registers that only EVEX can address.
var (
	zmmOperand  = regexp.MustCompile(`\bzmm[0-9]`)
	maskOperand = regexp.MustCompile(`\bk[0-7]\b`)
	extendedVec = regexp.MustCompile(`\b[xy]mm(1[6-9]|2[0-9]|3[01])\b`)

	// dataDirective matches one machine-code line of a kernel, which carries the listing of the
	// instruction it holds as the comment behind the bytes.
	dataDirective = regexp.MustCompile("^\t(BYTE|WORD|LONG|QUAD)\t\\$0x[0-9a-f]*\t// (.*)$")
)

// instructionPrefixes are the leading tokens that stand before the mnemonic of a listing line.
var instructionPrefixes = map[string]bool{
	"rep": true, "repz": true, "repnz": true, "lock": true, "bnd": true, "notrack": true,
	"xacquire": true, "xrelease": true,
}

// kernelFeatures returns the features the instructions of one kernel reach, each with the first
// instruction that reaches it, and the count of instructions the listing of the kernel holds. The keys of
// the map are the feature bits of this file.
func kernelFeatures(code string) (map[featureGate]string, int) {
	feats := map[featureGate]string{}
	listed := 0
	note := func(feat featureGate, text string) {
		if _, seen := feats[feat]; !seen {
			feats[feat] = text
		}
	}
	for _, line := range strings.Split(code, "\n") {
		m := dataDirective.FindStringSubmatch(line)
		if m == nil {
			continue
		}
		listed++
		text := strings.TrimSpace(strings.SplitN(m[2], "#", 2)[0])
		mnemonic := mnemonicOf(text)
		switch {
		case strings.HasPrefix(mnemonic, "vgf2p8"):
			note(featGFNI, text)
		case bmi1Mnemonics[mnemonic]:
			note(featBMI1, text)
		case bmi2Mnemonics[mnemonic]:
			note(featBMI2, text)
		}
		if feat, ok := singleMnemonics[mnemonic]; ok {
			note(feat, text)
		}
		for _, prefix := range fmaPrefixes {
			if strings.HasPrefix(mnemonic, prefix) {
				note(featFMA, text)
			}
		}
		for _, prefix := range f16cPrefixes {
			if strings.HasPrefix(mnemonic, prefix) {
				note(featF16C, text)
			}
		}
		if evexOnlyMnemonics[mnemonic] || zmmOperand.MatchString(text) ||
			maskOperand.MatchString(text) || extendedVec.MatchString(text) {
			note(featAVX512, text)
		}
		if strings.HasPrefix(mnemonic, "v") {
			note(featAVX2, text)
		}
	}
	return feats, listed
}

// mnemonicOf answers the mnemonic of one instruction of a listing, which the prefixes of a repeat, a
// lock or a memory-order hint precede.
func mnemonicOf(text string) string {
	fields := strings.Fields(text)
	for i, field := range fields {
		if !instructionPrefixes[field] {
			return strings.ToLower(fields[i])
		}
	}
	return ""
}

// generatedKernels returns the code of every kernel of the generated assembly files of amd64, keyed on
// the name the dispatch tables use. The code of a kernel is the machine-code block that the lowering
// writes for it. The block holds the listing of every instruction of the kernel as a comment.
func generatedKernels(t testing.TB) map[string]string {
	t.Helper()
	out := map[string]string{}
	for _, file := range amd64CodeFiles {
		text, err := os.ReadFile(file)
		if err != nil {
			t.Fatalf("read the generated assembly of amd64: %v", err)
		}
		name := ""
		var body strings.Builder
		flush := func() {
			if name != "" {
				out[name] = body.String()
				body.Reset()
			}
			name = ""
		}
		for _, line := range strings.Split(string(text), "\n") {
			if kernel, ok := machineCodeLabel(line); ok {
				flush()
				name = kernel
				continue
			}
			if strings.HasPrefix(line, "TEXT ·") {
				flush()
				continue
			}
			if name != "" && strings.HasPrefix(line, "\t") {
				body.WriteString(line)
				body.WriteString("\n")
			}
		}
		flush()
	}
	return out
}

// machineCodeLabel answers the kernel name of the line that opens the machine-code block of a kernel.
// The line is the TEXT line of the bytes, the label that the glue calls with the Kernel suffix.
func machineCodeLabel(line string) (string, bool) {
	const head = "TEXT ·"
	const tail = "Kernel(SB)"
	if !strings.HasPrefix(line, head) {
		return "", false
	}
	at := strings.Index(line, tail)
	if at < len(head) {
		return "", false
	}
	return line[len(head):at], true
}

// tableKernels returns the name of every kernel that the table literal of `varName` of `file` names, in
// the order of its entries. `pair` tells whether the entries are kernel pairs or rows. A kernel pair
// names its two kernels by position, and a row names its kernels by field. The test reads both lists from
// the source text, so it reaches the amd64 tables on an architecture that compiles neither of them.
func tableKernels(t testing.TB, file, varName string, pair bool) []string {
	t.Helper()
	fset := token.NewFileSet()
	parsed, err := parser.ParseFile(fset, file, nil, 0)
	if err != nil {
		t.Fatalf("parse %s: %v", file, err)
	}
	var names []string
	for _, decl := range parsed.Decls {
		gen, ok := decl.(*ast.GenDecl)
		if !ok || gen.Tok != token.VAR || len(gen.Specs) != 1 {
			continue
		}
		spec, ok := gen.Specs[0].(*ast.ValueSpec)
		if !ok || len(spec.Names) != 1 || spec.Names[0].Name != varName || len(spec.Values) != 1 {
			continue
		}
		lit, ok := spec.Values[0].(*ast.CompositeLit)
		if !ok {
			t.Fatalf("%s: %s is no composite literal", file, varName)
		}
		for _, entry := range lit.Elts {
			row, ok := entry.(*ast.CompositeLit)
			if !ok {
				t.Fatalf("%s: %s: entry %v is no row and no kernel pair", file, varName, entry)
			}
			if pair {
				for _, at := range pairKernelPos {
					if at >= len(row.Elts) {
						t.Fatalf("%s: %s: a kernel pair holds %d entries, want 5",
							file, varName, len(row.Elts))
					}
					names = appendKernelName(t, file, varName, row.Elts[at], names)
				}
				continue
			}
			for _, field := range row.Elts {
				key, ok := field.(*ast.KeyValueExpr)
				if !ok {
					t.Fatalf("%s: %s: row entry %v is no field", file, varName, field)
				}
				name, ok := key.Key.(*ast.Ident)
				if !ok {
					t.Fatalf("%s: %s: row field %v is no name", file, varName, key.Key)
				}
				if kernelField[name.Name] {
					names = appendKernelName(t, file, varName, key.Value, names)
				}
			}
		}
	}
	if len(names) == 0 {
		t.Fatalf("%s: %s names no kernel", file, varName)
	}
	return names
}

// appendKernelName adds the name of one kernel operand of a dispatch entry to `names`.
func appendKernelName(t testing.TB, file, varName string, expr ast.Expr, names []string) []string {
	t.Helper()
	kernel, ok := expr.(*ast.Ident)
	if !ok {
		t.Fatalf("%s: %s: kernel operand %v is no name", file, varName, expr)
	}
	return append(names, kernel.Name)
}

// TestGf256Amd64KernelsUseOnlyTheFeaturesOfTheirTable reads every kernel that a row, a kernel pair or a
// masked tail of the four dispatch tables of amd64 names. The test fails a kernel that runs an
// instruction of a feature the gate of its table does not check. The invariant is that a CPU which passes
// the gate of a table can run every kernel of that table.
func TestGf256Amd64KernelsUseOnlyTheFeaturesOfTheirTable(t *testing.T) {
	code := generatedKernels(t)
	for _, table := range amd64Tables {
		kernels := tableKernels(t, dispatchFile, table.rows, false)
		if table.pairs != "" {
			kernels = append(kernels, tableKernels(t, smallFile, table.pairs, true)...)
		}
		seen := map[string]bool{}
		for _, name := range kernels {
			if seen[name] {
				continue
			}
			seen[name] = true
			instructions, ok := code[name]
			if !ok {
				t.Errorf("%s table: kernel %s of the dispatch tables is in no generated assembly file",
					table.name, name)
				continue
			}
			feats, listed := kernelFeatures(instructions)
			if listed == 0 {
				t.Errorf("%s table: kernel %s holds no listing of its instructions", table.name, name)
				continue
			}
			for _, missing := range missingFeatures(feats, table.gate) {
				t.Errorf("%s table: kernel %s runs %s, which needs %s; the gate of the table checks %s",
					table.name, name, missing.instruction, missing.text, table.gate.named())
			}
		}
		t.Logf("%s table: %d kernels checked against a gate of %s",
			table.name, len(seen), table.gate.named())
	}
}

// unmetFeature is one feature that the instructions of a kernel reach and the gate of its table leaves
// out, with one instruction that reaches it.
type unmetFeature struct {
	text        string
	instruction string
}

// missingFeatures returns the features that `feats` holds and `gate` does not, in the order of
// featureNames.
func missingFeatures(feats map[featureGate]string, gate featureGate) []unmetFeature {
	var out []unmetFeature
	for _, f := range featureNames {
		if feats[f.feat] != "" && gate&f.feat == 0 {
			out = append(out, unmetFeature{text: f.text, instruction: feats[f.feat]})
		}
	}
	return out
}

// TestGf256Amd64GateNamesEveryFeatureTheKernelsReach checks the gate list of this file against the gate
// of the package. The check stops the guard above from passing on a feature list that the package never
// reads from the CPU. The invariant is that the gate of galois_cpu_amd64.go asks the CPU for every feature
// that a kernel of the tables can reach. The gate of the Rust crate reads the same instruction lists, so
// both gates of the architecture answer the same questions.
func TestGf256Amd64GateNamesEveryFeatureTheKernelsReach(t *testing.T) {
	text, err := os.ReadFile("galois_cpu_amd64.go")
	if err != nil {
		t.Fatalf("read the gate of the package: %v", err)
	}
	source := string(text)
	// The list holds the names the gate of the package gives the feature bits that the kernels of the
	// four tables reach. The list also holds the name of the register-state read that the widest tables
	// ask for.
	for _, want := range []string{
		"cpuFeatureAVX2", "cpuFeatureGFNI", "cpuFeature512F", "cpuFeature512DQ", "cpuFeature512BW",
		"cpuFeature512VL", "cpuFeatureBMI1", "cpuFeatureBMI2", "xcrAVX512",
	} {
		if !strings.Contains(source, want) {
			t.Errorf("the gate of galois_cpu_amd64.go reads no %s, which a kernel of the tables reaches",
				want)
		}
	}
}
