//! Runs the trained eyes network: 3x3 convolutions as matrix products, nothing else.

const MAGIC: &[u8; 8] = b"EYES1\n\0\0";
const KERNEL: usize = 9;
/// Output pixels per matrix product: large enough to be fast, small enough to stay in cache.
const CHUNK: usize = 4096;
const MAX_CHANNELS: usize = 1024;

/// Channels first, then rows, then columns.
#[derive(Clone, Debug)]
pub struct Grid {
    pub channels: usize,
    pub height: usize,
    pub width: usize,
    pub data: Vec<f32>,
}

struct Conv {
    inputs: usize,
    outputs: usize,
    stride: usize,
    relu: bool,
    weights: Vec<f32>,
    biases: Vec<f32>,
}

pub struct Net {
    first: Conv,
    down: Vec<[Conv; 2]>,
    up: Vec<Conv>,
    last: Conv,
}

/// `out = a * b` for row-major `a` (m x k), `b` (k x n).
fn multiply(m: usize, k: usize, n: usize, a: &[f32], b: &[f32], out: &mut [f32]) {
    assert!(a.len() >= m * k && b.len() >= k * n && out.len() >= m * n);
    #[cfg(target_os = "macos")]
    // SAFETY: the sizes were checked above and the slices do not overlap.
    unsafe {
        const ROW_MAJOR: i32 = 101;
        const AS_IS: i32 = 111;
        let (m, k, n) = (m as i32, k as i32, n as i32);
        cblas_sgemm(
            ROW_MAJOR,
            AS_IS,
            AS_IS,
            m,
            n,
            k,
            1.0,
            a.as_ptr(),
            k,
            b.as_ptr(),
            n,
            0.0,
            out.as_mut_ptr(),
            n,
        );
    }
    #[cfg(not(target_os = "macos"))]
    // SAFETY: the sizes were checked above and the slices do not overlap.
    unsafe {
        let (rows, cols) = (n as isize, 1);
        matrixmultiply::sgemm(
            m,
            k,
            n,
            1.0,
            a.as_ptr(),
            k as isize,
            1,
            b.as_ptr(),
            rows,
            cols,
            0.0,
            out.as_mut_ptr(),
            rows,
            cols,
        );
    }
}

#[cfg(target_os = "macos")]
#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    #[allow(clippy::too_many_arguments)]
    fn cblas_sgemm(
        order: i32,
        trans_a: i32,
        trans_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
}

struct Reader<'a>(&'a [u8]);

impl Reader<'_> {
    fn word(&mut self) -> Result<[u8; 4], String> {
        let (head, rest) = self.0.split_first_chunk().ok_or("the weights end early")?;
        self.0 = rest;
        Ok(*head)
    }

    fn number(&mut self) -> Result<usize, String> {
        Ok(u32::from_le_bytes(self.word()?) as usize)
    }

    fn floats(&mut self, n: usize) -> Result<Vec<f32>, String> {
        let v: Vec<f32> = (0..n)
            .map(|_| self.word().map(f32::from_le_bytes))
            .collect::<Result<_, _>>()?;
        match v.iter().all(|x| x.is_finite()) {
            true => Ok(v),
            false => Err("a weight is not a number".into()),
        }
    }
}

impl Conv {
    fn read(r: &mut Reader) -> Result<Self, String> {
        let [inputs, outputs, stride, relu] = [r.number()?, r.number()?, r.number()?, r.number()?];
        let sane = |n: usize| (1..=MAX_CHANNELS).contains(&n);
        if !sane(inputs) || !sane(outputs) || !(1..=2).contains(&stride) || relu > 1 {
            return Err("the weights do not describe this kind of network".into());
        }
        Ok(Self {
            inputs,
            outputs,
            stride,
            relu: relu == 1,
            weights: r.floats(inputs * outputs * KERNEL)?,
            biases: r.floats(outputs)?,
        })
    }

    fn run(&self, x: &Grid) -> Grid {
        assert_eq!(x.channels, self.inputs);
        let (h, w) = (
            x.height.div_ceil(self.stride),
            x.width.div_ceil(self.stride),
        );
        let rows_at_once = (CHUNK / w).max(1);
        let mut out = Grid {
            channels: self.outputs,
            height: h,
            width: w,
            data: vec![0.0; self.outputs * h * w],
        };
        let mut patches = vec![0.0; self.inputs * KERNEL * rows_at_once * w];
        let mut product = vec![0.0; self.outputs * rows_at_once * w];
        for top in (0..h).step_by(rows_at_once) {
            let rows = rows_at_once.min(h - top);
            let n = rows * w;
            self.collect(x, top, rows, w, &mut patches);
            let k = self.inputs * KERNEL;
            multiply(self.outputs, k, n, &self.weights, &patches, &mut product);
            for c in 0..self.outputs {
                let to = &mut out.data[(c * h + top) * w..][..n];
                for (o, p) in to.iter_mut().zip(&product[c * n..]) {
                    let v = p + self.biases[c];
                    *o = if self.relu { v.max(0.0) } else { v };
                }
            }
        }
        out
    }

    /// Neighbourhoods of `rows` output rows, one line per input channel and kernel place.
    fn collect(&self, x: &Grid, top: usize, rows: usize, w: usize, patches: &mut [f32]) {
        let n = rows * w;
        for c in 0..self.inputs {
            let plane = &x.data[c * x.height * x.width..][..x.height * x.width];
            for place in 0..KERNEL {
                let (dy, dx) = (place / 3, place % 3);
                let line = &mut patches[(c * KERNEL + place) * n..][..n];
                for row in 0..rows {
                    let to = &mut line[row * w..][..w];
                    let y = (top + row) * self.stride + dy;
                    if y == 0 || y > x.height {
                        to.fill(0.0);
                        continue;
                    }
                    let from = &plane[(y - 1) * x.width..][..x.width];
                    if self.stride == 1 {
                        shifted(from, dx, to);
                        continue;
                    }
                    for (col, t) in to.iter_mut().enumerate() {
                        let u = col * self.stride + dx;
                        *t = if u == 0 || u > x.width {
                            0.0
                        } else {
                            from[u - 1]
                        };
                    }
                }
            }
        }
    }
}

/// `from` moved by `dx - 1` places, with zero where nothing is.
fn shifted(from: &[f32], dx: usize, to: &mut [f32]) {
    let w = from.len();
    match dx {
        0 => {
            to[0] = 0.0;
            to[1..].copy_from_slice(&from[..w - 1]);
        }
        1 => to.copy_from_slice(from),
        _ => {
            to[..w - 1].copy_from_slice(&from[1..]);
            to[w - 1] = 0.0;
        }
    }
}

/// `small` doubled in size, followed by the channels of `skip`.
fn join(small: &Grid, skip: &Grid) -> Grid {
    let (h, w) = (skip.height, skip.width);
    let mut data = Vec::with_capacity((small.channels + skip.channels) * h * w);
    for c in 0..small.channels {
        let plane = &small.data[c * small.height * small.width..];
        for y in 0..h {
            let row = &plane[(y / 2) * small.width..][..small.width];
            data.extend((0..w).map(|x| row[x / 2]));
        }
    }
    data.extend_from_slice(&skip.data);
    Grid {
        channels: small.channels + skip.channels,
        height: h,
        width: w,
        data,
    }
}

impl Net {
    pub fn read(bytes: &[u8]) -> Result<Self, String> {
        let mut r = Reader(bytes.strip_prefix(MAGIC).ok_or("not an eyes weight file")?);
        let mut convs = Vec::new();
        while !r.0.is_empty() {
            convs.push(Conv::read(&mut r)?);
        }
        // first, two per step down, one per step up, last
        if convs.len() < 5 || (convs.len() - 2) % 3 != 0 {
            return Err("the network has a wrong number of layers".into());
        }
        let steps = (convs.len() - 2) / 3;
        let mut it = convs.into_iter();
        let mut next = || it.next().ok_or("the network has too few layers");
        let first = next()?;
        let down = (0..steps)
            .map(|_| Ok([next()?, next()?]))
            .collect::<Result<_, &str>>()?;
        let up = (0..steps).map(|_| next()).collect::<Result<_, _>>()?;
        let last = next()?;
        let net = Self {
            first,
            down,
            up,
            last,
        };
        net.check()?;
        Ok(net)
    }

    /// Every layer must accept what the layers before it give.
    fn check(&self) -> Result<(), String> {
        let mut widths = vec![self.first.outputs];
        for [a, b] in &self.down {
            let fits = Some(&a.inputs) == widths.last() && a.outputs == b.inputs && a.stride == 2;
            if !fits || b.stride != 1 {
                return Err("the layers going down do not fit".into());
            }
            widths.push(b.outputs);
        }
        let mut now = widths.pop().ok_or("no layers")?;
        for u in &self.up {
            let skip = widths.pop().ok_or("too many layers going up")?;
            if u.inputs != now + skip || u.stride != 1 {
                return Err("the layers going up do not fit".into());
            }
            now = u.outputs;
        }
        if self.last.inputs != now || self.first.stride != 1 || self.last.stride != 1 {
            return Err("the last layer does not fit".into());
        }
        Ok(())
    }

    pub fn inputs(&self) -> usize {
        self.first.inputs
    }

    pub fn outputs(&self) -> usize {
        self.last.outputs
    }

    /// Picture sides must be multiples of this.
    pub fn side_step(&self) -> usize {
        1 << self.down.len()
    }

    pub fn run(&self, x: &Grid) -> Grid {
        let mut levels = vec![self.first.run(x)];
        for [a, b] in &self.down {
            let y = b.run(&a.run(levels.last().expect("starts with one")));
            levels.push(y);
        }
        let mut y = levels.pop().expect("starts with one");
        for u in &self.up {
            let skip = levels.pop().expect("one per step, checked on reading");
            y = u.run(&join(&y, &skip));
        }
        self.last.run(&y)
    }
}
