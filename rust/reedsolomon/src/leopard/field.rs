//! The arithmetic of the two fields of the Leopard codecs, and the tables the transforms read.
//!
//! The elements of a field are the values of one unsigned integer type. Adding two elements is the
//! binary exclusive-or. The nonzero elements are the powers of the generator `x`, so the product of two
//! of them is the sum of their exponents, modulo the order of that group.
//!
//! A shard holds an element by its coordinates in the Cantor basis of the field, not by its polynomial.
//! Bit `i` of the coordinates says whether the element holds basis element `i`. The transform needs that
//! basis. Every table below is indexed by coordinates or by exponents.
//!
//! An exponent runs from 0 to the order of the group. The two ends name the same element, the element 1.
//! The skew table and the logarithm table use the order as the mark of the element 0, which no power of
//! the generator reaches.

use crate::machine_leo::Form;
use std::fmt::Debug;

/// The integer type that holds one element of a field, or one exponent.
pub(crate) trait Element:
    Copy + Default + Eq + Debug + Into<usize> + Send + Sync + 'static
{
    /// The width of an element.
    const BITS: u32;

    /// The bytes of an element.
    const BYTES: usize = Self::BITS as usize / 8;

    /// The number of elements of the field.
    const COUNT: usize = 1 << Self::BITS;

    /// The number of nonzero elements, which is the order of their group and the modulus of every
    /// exponent.
    const ORDER: Self;

    /// The polynomial that reduces a product, with its highest bit.
    const POLYNOMIAL: usize;

    /// The Cantor basis: entry `i` is the element that coordinate `i` stands for.
    const BASIS: &'static [Self];

    /// The element that the low bits of `value` hold.
    fn from_low_bits(value: usize) -> Self;

    /// The tables of the field. The first call builds them.
    fn tables() -> &'static Tables<Self>;

    /// What machine code of one form reads of every constant of the field, by exponent. The first call
    /// builds the answer with [`constants`](super::kernel::constants).
    fn constants(form: Form) -> &'static [u64];

    // The operations below are the plain Rust form of the methods of `Kernels`. The exponent never stands
    // for the element 0 or 1 in a multiply, and never for the element 0 in a butterfly.

    /// `output = input * constant`.
    fn multiply(output: &mut [u8], input: &[u8], exponent: Self);

    /// `output ^= input * constant`.
    fn multiply_add(output: &mut [u8], input: &[u8], exponent: Self);

    /// `y ^= x`, then `x ^= y * constant`.
    fn inverse_butterfly(x: &mut [u8], y: &mut [u8], exponent: Self);

    /// `x ^= y * constant`, then `y ^= x`.
    fn forward_butterfly(x: &mut [u8], y: &mut [u8], exponent: Self);

    /// The element, or the exponent, as an index of a table.
    fn index(self) -> usize {
        self.into()
    }
}

/// The tables of one field.
#[derive(Debug)]
pub(crate) struct Tables<E> {
    /// The coordinates of the element of each exponent. The entry of the order repeats entry 0.
    pub(crate) exp: Vec<E>,
    /// The exponent of the element that each index holds the coordinates of. Entry 0 holds the order.
    pub(crate) log: Vec<E>,
    /// The exponent that each butterfly of a transform multiplies with. The order stands for the element
    /// 0, and it stands at the indices that are a power of two minus one.
    pub(crate) skew: Vec<E>,
    /// The Walsh-Hadamard transform of `log`, whose entry 0 counts as 0 there.
    pub(crate) log_walsh: Vec<E>,
}

impl<E: Element> Tables<E> {
    /// Builds the tables of the field.
    pub(crate) fn build() -> Self {
        let mut tables = Self {
            exp: vec![E::default(); E::COUNT],
            log: Vec::new(),
            skew: vec![E::default(); E::ORDER.index()],
            log_walsh: Vec::new(),
        };
        tables.fill_logarithms();
        tables.fill_skew();
        tables.log_walsh = tables.log.clone();
        tables.log_walsh[0] = E::default();
        walsh_transform(&mut tables.log_walsh);
        tables
    }

    /// The product of the element with the coordinates `element` and the element of `exponent`.
    pub(crate) fn product(&self, element: E, exponent: E) -> E {
        if element == E::default() {
            return element;
        }
        self.exp[add_exponents(self.log[element.index()], exponent).index()]
    }

    /// Fills `exp` and `log`.
    fn fill_logarithms(&mut self) {
        // The walk over the powers of the generator meets every nonzero element once. It gives the
        // exponent of each polynomial.
        let mut exponents = vec![E::ORDER; E::COUNT];
        let mut polynomial = 1;
        for exponent in 0..E::ORDER.index() {
            exponents[polynomial] = E::from_low_bits(exponent);
            polynomial <<= 1;
            if polynomial >= E::COUNT {
                polynomial ^= E::POLYNOMIAL;
            }
        }
        self.log = (0..E::COUNT)
            .map(|coordinates| {
                let polynomial = E::BASIS
                    .iter()
                    .enumerate()
                    .filter(|&(bit, _)| coordinates >> bit & 1 == 1)
                    .fold(0, |sum, (_, element)| sum ^ element.index());
                exponents[polynomial]
            })
            .collect();
        for (coordinates, exponent) in self.log.iter().enumerate() {
            self.exp[exponent.index()] = E::from_low_bits(coordinates);
        }
        self.exp[E::ORDER.index()] = self.exp[0];
    }

    /// Fills `skew`, one layer of the transform after the other. The layers add elements, so the table
    /// holds elements until the last step turns each of them into its exponent.
    fn fill_skew(&mut self) {
        let layers = E::BITS as usize - 1;
        // Entry `i` starts as the element with only coordinate `i + 1`. Each layer turns its own entry
        // into an exponent and prepares the entries after it for the next layer.
        let mut steps: Vec<E> = (1..=layers).map(|i| E::from_low_bits(1 << i)).collect();
        let log_of_sum_with_one = |log: &[E], element: E| log[element.index() ^ 1];
        for layer in 0..layers {
            let first = (1 << layer) - 1;
            self.skew[first] = E::default();
            for (i, step) in steps.iter().enumerate().skip(layer) {
                let half = 1 << (i + 1);
                for j in (first..half).step_by(1 << (layer + 1)) {
                    self.skew[j + half] = E::from_low_bits(self.skew[j].index() ^ step.index());
                }
            }
            let own = steps[layer];
            let divisor = self.product(own, log_of_sum_with_one(&self.log, own));
            let scale = inverse_exponent(self.log[divisor.index()]);
            for step in &mut steps[layer + 1..] {
                let exponent = add_exponents(log_of_sum_with_one(&self.log, *step), scale);
                *step = self.product(*step, exponent);
            }
        }
        for entry in &mut self.skew {
            *entry = self.log[entry.index()];
        }
    }
}

/// The products of one constant with every element that holds a single group of four coordinates. Entry
/// `x` of table `q` is the product of the element with the coordinates `x << (4 * q)` and the element of
/// `exponent`.
///
/// A multiply by a constant is linear, so the product of any element is the exclusive-or of one entry
/// per table. `N` is a quarter of the bits of the element. A kernel that looks bytes up in tables of 16
/// entries builds its tables from this answer.
pub(crate) fn nibble_products<E: Element, const N: usize>(exponent: E) -> [[E; 16]; N] {
    let tables = E::tables();
    std::array::from_fn(|q| {
        std::array::from_fn(|x| tables.product(E::from_low_bits(x << (4 * q)), exponent))
    })
}

/// The sum of two exponents modulo the order. A sum of 0 may come out as 0 or as the order.
fn add_exponents<E: Element>(a: E, b: E) -> E {
    let sum = a.index() + b.index();
    E::from_low_bits(sum + (sum >> E::BITS))
}

/// The difference of two exponents modulo the order. A difference of 0 comes out as 0.
fn subtract_exponents<E: Element>(a: E, b: E) -> E {
    let difference = a.index().wrapping_sub(b.index());
    // A negative difference wraps around, and its high bits then hold -1 modulo the field size.
    E::from_low_bits(difference.wrapping_add(difference >> E::BITS))
}

/// The exponent of the inverse of the element of `exponent`.
pub(crate) fn inverse_exponent<E: Element>(exponent: E) -> E {
    E::from_low_bits(E::ORDER.index() - exponent.index())
}

/// Replaces the exponents of `values` by their Walsh-Hadamard transform. The count of values is a power
/// of two.
fn walsh_transform<E: Element>(values: &mut [E]) {
    let mut distance = 1;
    while distance < values.len() {
        for block in values.chunks_exact_mut(2 * distance) {
            let (lower, upper) = block.split_at_mut(distance);
            for (a, b) in lower.iter_mut().zip(upper) {
                (*a, *b) = (add_exponents(*a, *b), subtract_exponents(*a, *b));
            }
        }
        distance *= 2;
    }
}

/// Folds the transformed logarithms of the field to `size` entries, for the error locators of a rebuild
/// of that size. The size is a power of two that is at most the size of the field.
pub(crate) fn fold_walsh<E: Element>(size: usize) -> Vec<E> {
    let mut folded = vec![E::default(); size];
    for run in E::tables().log_walsh.chunks_exact(size) {
        for (sum, &entry) in folded.iter_mut().zip(run) {
            *sum = add_exponents(*sum, entry);
        }
    }
    folded
}

/// The error locator of a loss pattern: the exponent of the factor of each position. `missing` says for
/// each position whether it is lost, and `folded_walsh` is the answer of [`fold_walsh`] for the same
/// count of positions.
///
/// The locator is a Walsh-Hadamard transform over the whole field: transform the pattern, multiply it
/// with the transformed logarithms, and transform it back. A pattern without losses past `size` has a
/// transform that repeats every `size` entries, and the codec reads only the first `size` factors. The
/// repeated blocks therefore add up before the second transform, which leaves two transforms of `size`
/// entries.
pub(crate) fn error_locator<E: Element>(
    missing: impl Iterator<Item = bool>,
    folded_walsh: &[E],
) -> Vec<E> {
    let mut values: Vec<E> = missing
        .map(|lost| E::from_low_bits(usize::from(lost)))
        .collect();
    debug_assert_eq!(values.len(), folded_walsh.len());
    walsh_transform(&mut values);
    for (value, &factor) in values.iter_mut().zip(folded_walsh) {
        *value = E::from_low_bits(value.index() * factor.index() % E::ORDER.index());
    }
    walsh_transform(&mut values);
    values
}
