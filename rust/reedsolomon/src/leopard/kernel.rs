//! The operations of a Leopard codec on buffers. Machine code does the work, and plain Rust where no set fits the CPU.

use super::field::Element;
use crate::constant::Form;
use crate::machine_leo::{Block, Buffers, Butterfly, LeoKernels, Source};
use crate::options::IsaSet;
use std::marker::PhantomData;

/// The kernels of a codec. The buffers of a call have one length, a multiple of [`UNIT`](super::UNIT).
///
/// An exponent names a constant. The order of the field stands for 0 in a butterfly, and for 1 in a multiply.
#[derive(Clone, Copy)]
pub(crate) struct Kernels<E> {
    machine: Option<LeoKernels>,
    /// All constants by exponent, as the set reads them.
    constants: &'static [u64],
    field: PhantomData<E>,
}

impl<E> std::fmt::Debug for Kernels<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let name = self.machine.map(LeoKernels::name);
        f.debug_tuple("Kernels").field(&name).finish()
    }
}

impl<E: Element> Kernels<E> {
    /// The fastest code for this CPU without the instruction sets `isa_off`.
    pub(crate) fn allowed(isa_off: IsaSet) -> Self {
        Self::over(LeoKernels::allowed(E::BYTES, isa_off).next())
    }

    fn over(machine: Option<LeoKernels>) -> Self {
        Self {
            machine,
            constants: machine.map_or(&[], |set| E::constants(set.form())),
            field: PhantomData,
        }
    }

    /// Whether a step can add its result to a sum.
    pub(crate) fn can_add(&self) -> bool {
        self.machine.is_some()
    }

    fn constant(&self, set: LeoKernels, exponent: E) -> &'static [u64] {
        &self.constants[exponent.index() * set.words()..][..set.words()]
    }

    /// The constant of a butterfly, or `None` for 0.
    fn factor(&self, set: LeoKernels, exponent: E) -> Option<&'static [u64]> {
        (exponent != E::ORDER).then(|| self.constant(set, exponent))
    }

    /// Adds `input` to `output`.
    pub(crate) fn add(&self, output: &mut [u8], input: &[u8]) {
        let done = self.machine.map_or(0, |set| set.add(output, input));
        for (output, input) in output[done..].iter_mut().zip(&input[done..]) {
            *output ^= input;
        }
    }

    /// Sets `output` to `input` times a constant.
    pub(crate) fn multiply(&self, output: &mut [u8], input: &[u8], exponent: E) {
        if exponent == E::default() || exponent == E::ORDER {
            output.copy_from_slice(input);
            return;
        }
        match self.machine {
            Some(set) => set.multiply(output, input, self.constant(set, exponent), true),
            None => {
                output.fill(0);
                E::multiply_add(output, input, exponent);
            }
        }
    }

    /// Adds `input` times a constant to `output`.
    pub(crate) fn multiply_add(&self, output: &mut [u8], input: &[u8], exponent: E) {
        if exponent == E::default() || exponent == E::ORDER {
            self.add(output, input);
            return;
        }
        match self.machine {
            Some(set) => set.multiply(output, input, self.constant(set, exponent), false),
            None => E::multiply_add(output, input, exponent),
        }
    }

    /// Runs one layer of a transform. The call reads `from`, or `to` itself without it.
    pub(crate) fn layer(
        &self,
        butterfly: Butterfly,
        to: &mut Buffers,
        from: Option<Source>,
        block: Block,
        exponent: E,
    ) {
        if let Some(set) = self.machine {
            set.layers(butterfly, to, from, block, [self.factor(set, exponent)]);
            return;
        }
        assert_ne!(butterfly, Butterfly::InverseAdd);
        for x in block.first..block.first + block.stride {
            let y = x + block.stride;
            if let Some(from) = from {
                to.get_mut(x).copy_from_slice(from.get(x));
                to.get_mut(y).copy_from_slice(from.get(y));
            }
            let [x, y] = to.pair_mut(x, y);
            if butterfly == Butterfly::Inverse {
                self.add(y, x);
            }
            if exponent != E::ORDER {
                E::multiply_add(x, y, exponent);
            }
            if butterfly == Butterfly::Forward {
                self.add(y, x);
            }
        }
    }

    /// Runs two layers of a transform over the block of four strides that starts at the buffer `first`. The exponents
    /// belong to the pairs of the first half, to the pairs across the halves, and to those of the second half.
    pub(crate) fn layers(
        &self,
        butterfly: Butterfly,
        to: &mut Buffers,
        from: Option<Source>,
        block: Block,
        exponents: [E; 3],
    ) {
        if let Some(set) = self.machine {
            let constants = exponents.map(|exponent| self.factor(set, exponent));
            set.layers(butterfly, to, from, block, constants);
            return;
        }
        let Block { first, stride } = block;
        let halves = [first, first + 2 * stride].map(|first| Block { first, stride });
        let across = Block {
            first,
            stride: 2 * stride,
        };
        let [low, both, high] = exponents;
        let forward = butterfly == Butterfly::Forward;
        if forward {
            self.layer(butterfly, to, from, across, both);
        }
        for (half, exponent) in halves.into_iter().zip([low, high]) {
            self.layer(butterfly, to, from.filter(|_| !forward), half, exponent);
        }
        if !forward {
            self.layer(butterfly, to, None, across, both);
        }
    }
}

/// Builds all constants of the field in the form that machine code reads.
pub(crate) fn constants<E: Element>(form: Form) -> Vec<u64> {
    let tables = E::tables();
    let mut words = vec![0; E::COUNT * E::BYTES * E::BYTES * form.words()];
    let mut parts = words.chunks_exact_mut(form.words());
    for exponent in 0..E::COUNT {
        for (output, input) in (0..E::BYTES).flat_map(|o| (0..E::BYTES).map(move |i| (o, i))) {
            let product = |byte: u8| {
                let element = E::from_low_bits(usize::from(byte) << (8 * input));
                let product = tables.product(element, E::from_low_bits(exponent));
                (product.index() >> (8 * output)) as u8
            };
            form.fill(
                product,
                parts
                    .next()
                    .expect("a constant has a part per pair of bytes"),
            );
        }
    }
    words
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::leopard::UNIT;
    use crate::leopard::tests::common::Rand;
    use crate::machine_leo::Inputs;
    use Butterfly::{Forward, Inverse, InverseAdd};

    /// The bytes on either side of a buffer that no call may change.
    const GUARD: usize = 64;

    /// Four groups of two buffers are two groups of four.
    const BUFFERS: usize = 8;

    #[derive(Clone, Copy, Debug)]
    enum Op {
        Add,
        Multiply,
        MultiplyAdd,
        /// One layer over the pairs of buffers that are 4 apart.
        Layer(Butterfly),
        /// Two layers over the block of all buffers.
        Layers(Butterfly),
    }

    /// Runs `op`. A layer reads `from`, and without it the buffers that it writes.
    fn run<E: Element>(
        kernels: &Kernels<E>,
        op: Op,
        mut to: Buffers,
        from: Option<&Inputs>,
        exponents: [E; 3],
    ) {
        let from = from.map(Inputs::as_source);
        let last = exponents[2];
        let block = |stride| Block { first: 0, stride };
        match op {
            Op::Layer(butterfly) => kernels.layer(butterfly, &mut to, from, block(4), last),
            Op::Layers(butterfly) => kernels.layers(butterfly, &mut to, from, block(2), exponents),
            _ => {
                let [output, input] = to.pair_mut(0, 1);
                match op {
                    Op::Add => kernels.add(output, input),
                    Op::Multiply => kernels.multiply(output, input, last),
                    _ => kernels.multiply_add(output, input, last),
                }
            }
        }
    }

    fn sum<E: Element>(a: E, b: E) -> E {
        E::from_low_bits(a.index() ^ b.index())
    }

    /// The operation on one element of each buffer, from its definition. `from` holds what a layer reads.
    fn define<E: Element>(op: Op, to: &mut [E; BUFFERS], from: [E; BUFFERS], exponents: [E; 3]) {
        let tables = E::tables();
        let [first, both, second] = exponents;
        let times = |a, exponent| match exponent == E::ORDER {
            true => E::default(),
            false => tables.product(a, exponent),
        };
        let inverse = |x: &mut [E; BUFFERS], a: usize, b: usize, exponent| {
            x[b] = sum(x[b], x[a]);
            x[a] = sum(x[a], times(x[b], exponent));
        };
        let forward = |x: &mut [E; BUFFERS], a: usize, b: usize, exponent| {
            x[a] = sum(x[a], times(x[b], exponent));
            x[b] = sum(x[b], x[a]);
        };
        let mut x = from;
        let butterfly = match op {
            Op::Add => return to[0] = sum(to[0], to[1]),
            Op::Multiply => return to[0] = tables.product(to[1], second),
            Op::MultiplyAdd => return to[0] = sum(to[0], tables.product(to[1], second)),
            Op::Layer(Forward) => {
                (0..4).for_each(|i| forward(&mut x, i, i + 4, second));
                Forward
            }
            Op::Layer(butterfly) => {
                (0..4).for_each(|i| inverse(&mut x, i, i + 4, second));
                butterfly
            }
            Op::Layers(Forward) => {
                (0..4).for_each(|i| forward(&mut x, i, i + 4, both));
                for i in 0..2 {
                    forward(&mut x, i, i + 2, first);
                    forward(&mut x, i + 4, i + 6, second);
                }
                Forward
            }
            Op::Layers(butterfly) => {
                for i in 0..2 {
                    inverse(&mut x, i, i + 2, first);
                    inverse(&mut x, i + 4, i + 6, second);
                }
                (0..4).for_each(|i| inverse(&mut x, i, i + 4, both));
                butterfly
            }
        };
        for (to, x) in to.iter_mut().zip(x) {
            *to = if butterfly == InverseAdd {
                sum(*to, x)
            } else {
                x
            };
        }
    }

    /// The elements of a buffer. A unit holds the low bytes of its elements first.
    fn elements<E: Element>(buffer: &[u8]) -> Vec<E> {
        let count = UNIT / E::BYTES;
        let element = |unit: &[u8], i: usize| {
            let bytes = (0..E::BYTES).map(|byte| usize::from(unit[byte * count + i]) << (8 * byte));
            E::from_low_bits(bytes.sum())
        };
        buffer
            .as_chunks::<UNIT>()
            .0
            .iter()
            .flat_map(|unit| (0..count).map(move |i| element(unit, i)))
            .collect()
    }

    /// Runs one operation on random buffers that start at odd addresses, and compares every element with the
    /// definition and every byte beside the buffers with what it was.
    fn check<E: Element>(
        kernels: &Kernels<E>,
        op: Op,
        apart: bool,
        bytes: usize,
        exponents: [E; 3],
    ) {
        let at = format!("{kernels:?} {op:?} of {bytes} bytes with {exponents:?}, apart {apart}");
        let mut rand = Rand {
            state: bytes as u64,
        };
        let old: [Vec<u8>; BUFFERS] = std::array::from_fn(|_| rand.bytes(bytes + 3 * GUARD));
        let other: [Vec<u8>; BUFFERS] = std::array::from_fn(|_| rand.bytes(bytes + 3 * GUARD));
        let range = |index: usize| {
            let start = GUARD + 1 + 2 * ((7 * index + bytes / UNIT) % 32);
            start..start + bytes
        };
        let mut new = old.clone();
        let buffers = new.iter_mut().enumerate();
        let to = Buffers::new(buffers.map(|(i, buffer)| &mut buffer[range(i)]), bytes);
        let inputs = other.iter().enumerate();
        let from = Inputs::new(
            Vec::new(),
            inputs.map(|(i, buffer)| &buffer[range(i)]),
            bytes,
        );
        run(kernels, op, to, apart.then_some(&from), exponents);

        let read = |buffers: &[Vec<u8>; BUFFERS]| -> [Vec<E>; BUFFERS] {
            std::array::from_fn(|index| elements(&buffers[index][range(index)]))
        };
        let (before, after) = (read(&old), read(&new));
        let source = if apart { read(&other) } else { before.clone() };
        for i in 0..before[0].len() {
            let mut want = std::array::from_fn(|index| before[index][i]);
            let source = std::array::from_fn(|index| source[index][i]);
            define(op, &mut want, source, exponents);
            let got: [E; BUFFERS] = std::array::from_fn(|index| after[index][i]);
            assert_eq!(got, want, "{at}: element {i}");
        }
        for (index, (old, new)) in old.iter().zip(&new).enumerate() {
            let range = range(index);
            assert!(
                old[..range.start] == new[..range.start],
                "{at}: buffer {index}"
            );
            assert!(old[range.end..] == new[range.end..], "{at}: buffer {index}");
        }
    }

    /// Every set that the CPU runs and the plain Rust follow the definition of each operation.
    fn check_field<E: Element>() {
        let sets = LeoKernels::allowed(E::BYTES, IsaSet::default()).map(Some);
        for kernels in sets.chain([None]).map(Kernels::<E>::over) {
            let last = E::ORDER.index();
            for units in [1, 2, 3, 4, 5, 7, 65] {
                let check = |op, apart, exponents| {
                    check(&kernels, op, apart, units * UNIT, exponents);
                };
                for exponent in [0, 1, 2, 77, last - 1, last] {
                    let near = |step| E::from_low_bits((exponent + step) % last);
                    let own = E::from_low_bits(exponent);
                    let exponents = [near(5), near(9), near(3)];
                    for op in [Op::Add, Op::Multiply, Op::MultiplyAdd] {
                        check(op, false, [own; 3]);
                    }
                    for apart in [false, true] {
                        for butterfly in [Inverse, Forward] {
                            check(Op::Layer(butterfly), apart, [own; 3]);
                            check(Op::Layers(butterfly), apart, exponents);
                            check(Op::Layers(butterfly), apart, [E::ORDER, E::ORDER, near(3)]);
                        }
                    }
                    if kernels.can_add() {
                        check(Op::Layers(InverseAdd), true, exponents);
                    }
                }
            }
        }
    }

    #[test]
    fn every_set_follows_the_definitions() {
        check_field::<u8>();
        check_field::<u16>();
    }

    /// A caller that takes the vector base of an architecture away gets the plain Rust.
    #[test]
    fn a_set_that_needs_a_set_taken_away_is_skipped() {
        let none = IsaSet::AVX2.with(IsaSet::NEON);
        assert!(!Kernels::<u8>::allowed(none).can_add());
        assert!(!Kernels::<u16>::allowed(none).can_add());
    }
}
