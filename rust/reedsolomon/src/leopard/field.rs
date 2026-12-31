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

use crate::constant::Form;
use std::fmt::Debug;

/// The type of an element, and also of an exponent.
pub(crate) trait Element:
    Copy + Default + Eq + Debug + Into<usize> + Send + Sync + 'static
{
    /// The bits of an element.
    const BITS: u32;

    /// The bytes of an element.
    const BYTES: usize = Self::BITS as usize / 8;

    /// The count of elements.
    const COUNT: usize = 1 << Self::BITS;

    /// The count of nonzero elements, which is the modulus of the exponents.
    const ORDER: Self;

    /// Reduces a product. It includes its highest bit.
    const POLYNOMIAL: usize;

    /// The most bytes of a shard that one pass codes.
    const MAX_CHUNK: usize;
    /// Entry `i` is the element that coordinate `i` stands for. Another basis would give other parity bytes.
    const BASIS: &'static [Self];

    fn from_low_bits(value: usize) -> Self;

    /// The tables, built by the first call.
    fn tables() -> &'static Tables<Self>;

    /// All constants of the field by exponent, as machine code of this form reads them. The first call builds them.
    fn constants(form: Form) -> &'static [u64];

    /// `output ^= input * constant` in Rust. The constant is not 0.
    fn multiply_add(output: &mut [u8], input: &[u8], exponent: Self);

    fn index(self) -> usize {
        self.into()
    }
}

#[derive(Debug)]
pub(crate) struct Tables<E> {
    /// The element of each exponent, by its coordinates.
    pub(crate) exp: Vec<E>,
    /// The exponent of each element. That of the element 0 is the order.
    pub(crate) log: Vec<E>,
    /// The constants of the butterflies as exponents. Entries at a power of two minus one are the element 0.
    pub(crate) skew: Vec<E>,
    /// The Walsh-Hadamard transform of `log`, with entry 0 taken as 0.
    pub(crate) log_walsh: Vec<E>,
}

impl<E: Element> Tables<E> {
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

    /// The product of `element` and the element with this exponent.
    pub(crate) fn product(&self, element: E, exponent: E) -> E {
        if element == E::default() {
            return element;
        }
        self.exp[add_exponents(self.log[element.index()], exponent).index()]
    }

    fn fill_logarithms(&mut self) {
        // `log` in the ordinary basis, where a multiply by the generator is a shift.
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

    /// Fills `skew` layer by layer. The layers add elements, so the entries become exponents only at the end.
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

/// The products of a constant with every element that has only one group of four bits. Entry `x` of table `q` is the
/// product with `x << (4 * q)`. `N` is a quarter of the bits of the element.
///
/// A multiply is linear, so the product of any element is the XOR of one entry per table.
pub(crate) fn nibble_products<E: Element, const N: usize>(exponent: E) -> [[E; 16]; N] {
    let tables = E::tables();
    std::array::from_fn(|q| {
        std::array::from_fn(|x| tables.product(E::from_low_bits(x << (4 * q)), exponent))
    })
}

/// The sum modulo the order. It may be the order instead of 0, which names the same element.
fn add_exponents<E: Element>(a: E, b: E) -> E {
    let sum = a.index() + b.index();
    E::from_low_bits(sum + (sum >> E::BITS))
}

/// The difference modulo the order.
fn subtract_exponents<E: Element>(a: E, b: E) -> E {
    let difference = a.index().wrapping_sub(b.index());
    // The shift folds the borrow of a negative difference back in.
    E::from_low_bits(difference.wrapping_add(difference >> E::BITS))
}

/// The exponent of 1/x, for the element x with this exponent.
pub(crate) fn inverse_exponent<E: Element>(exponent: E) -> E {
    E::from_low_bits(E::ORDER.index() - exponent.index())
}

/// Transforms `values` in place. Their count is a power of two.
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

/// Prepares `log_walsh` for the error locators of a rebuild over `size` positions, a power of two.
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
