//! A list lives until the next score, so even long batches need only one
//! row of work space. Member order and class order are independent.
use super::{ClassScore, CsrMatrix, DenseMatrix, Embeddings, Predictor, Row, Shortlist};
use crate::{
    Ensemble,
    model::row::Features,
    predict::{Kernel, ensemble},
};
use anyhow::{Context, Result, ensure};

/// A reusable class shortlist for one CPU caller. Construct with
/// [`Predictor::class_session`], [`crate::TemperatureScaled::class_session`]
/// or [`Ensemble::class_session`]. Keep the model loaded across callers
/// and create one session per caller.
///
/// Results borrow the session; call `.to_vec()` to keep a list. Each
/// batch visits rows in order on the calling thread. Its callback receives
/// the zero-based row index and exactly `k` results. A bad row, scoring
/// error or callback error stops delivery immediately. Earlier callbacks
/// are not rolled back. A new call starts fresh, even after an error.
pub struct ClassSession<'a> {
    model: &'a Predictor,
    numeric: Vec<f32>,
    levels: Vec<usize>,
    scorer: Scorer<'a>,
}

enum Heads<'a> {
    Independent(Vec<Kernel<'a>>),
    #[cfg(not(feature = "torch"))]
    Shared(crate::model::row::SharedLayers<'a>),
}

struct Scorer<'a> {
    heads: Heads<'a>,
    members: usize,
    work: Vec<f32>,
    logits: Vec<f32>,
    sums: Vec<f64>,
    list: Shortlist,
    scale: f64,
    k: usize,
}

impl Predictor {
    /// Prepare to score successive rows with a fixed list length, from
    /// one through the number of classes. Supports binary and multiclass
    /// networks, including native shared ensembles. Uses the serial packed
    /// CPU kernel even with a thread pool. With `torch`, load on CPU;
    /// overlapping sessions share a packed copy of uncached weights. LibTorch batch
    /// operations may round close scores differently.
    ///
    /// ```no_run
    /// # fn example(model: &tabrivet::Predictor, rows: &[tabrivet::Row<'_>]) -> anyhow::Result<()> {
    /// let mut guesses = model.class_session(2)?;
    /// guesses.for_each(rows, |i, top| {
    ///     println!("Row {i}: {} or {}", top[0].class, top[1].class);
    ///     Ok(())
    /// })?;
    /// # Ok(()) }
    /// ```
    pub fn class_session(&self, k: usize) -> Result<ClassSession<'_>> {
        ClassSession::new(std::slice::from_ref(self), k, 1.)
    }
}

impl Ensemble {
    /// Borrow the resident classifiers from [`Self::load`] to serve one
    /// [class shortlist](Self::top_classes) at a time. Encode each row
    /// once, accumulate all class probabilities in member order, then
    /// select `k`. The same CPU rules as [`Predictor::class_session`]
    /// apply. For streamed models use [`Self::top_classes_batch`].
    pub fn class_session(&self, k: usize) -> Result<ClassSession<'_>> {
        let models = self
            .resident_members()
            .context("class_session requires resident models; use Ensemble::load")?;
        ClassSession::new(models, k, 1.)
    }
}

impl<'a> Heads<'a> {
    fn new(models: &'a [Predictor]) -> Result<Self> {
        #[cfg(not(feature = "torch"))]
        if let [m] = models
            && m.profile.model.shared_members > 1
        {
            return Ok(Self::Shared(crate::model::row::SharedLayers::new(
                &m.net, &m.profile,
            )));
        }
        let mut heads = Vec::with_capacity(models.len());
        for model in models {
            let head = Kernel::new(model)?;
            ensure!(head.cpu().is_some(), "class_session requires CPU models");
            heads.push(head);
        }
        Ok(Self::Independent(heads))
    }

    fn forward(
        &self,
        x: Features<'_>,
        member: usize,
        work: &mut [f32],
        logits: &mut [f32],
    ) -> Result<()> {
        let heads = match self {
            Self::Independent(heads) => heads,
            #[cfg(not(feature = "torch"))]
            Self::Shared(net) => return net.forward(x, member, work, logits),
        };
        let net = heads[member].cpu().expect("checked CPU model");
        let (hidden, delta) = work.split_at_mut(work.len() / 2);
        match x {
            Features::Dense(values) => net.forward(values, hidden, delta, logits),
            Features::Mixed(values, levels) => {
                net.forward_mixed(values, levels.iter().copied(), hidden, delta, logits)
            }
            Features::Sparse(entries) => net.forward_sparse(entries, hidden, delta, logits),
        }
    }
}

impl Scorer<'_> {
    fn score(&mut self, x: Features<'_>) -> Result<&[ClassScore]> {
        for j in 0..self.members {
            self.heads
                .forward(x, j, &mut self.work, &mut self.logits)
                .with_context(|| format!("scoring member {}", j + 1))?;
            if self.members == 1 {
                // Rank the logits even if the probabilities round to a tie.
                return Ok(self.list.select(&self.logits, self.k, self.scale));
            }
            ensemble::accumulate_classes(&mut self.sums, &mut self.list.weights, &self.logits, j);
        }
        let best = ensemble::finish_class(&mut self.sums, self.members as f64)?;
        Ok(self
            .list
            .select_mean(&mut self.sums, best, self.k, self.scale))
    }
}

impl<'a> ClassSession<'a> {
    pub(in crate::predict) fn new(models: &'a [Predictor], k: usize, scale: f64) -> Result<Self> {
        let model = models.first().context("missing classifier")?;
        let p = model.profile();
        p.check_classes(k)?;
        let heads = Heads::new(models)?;
        // An ensemble always consists of independent single-head networks.
        let members = if models.len() == 1 {
            p.model.shared_members
        } else {
            models.len()
        };
        let classes = p.schema.classes.unwrap_or(2);
        let list = Shortlist {
            order: Vec::with_capacity(if k > 1 {
                classes
            } else {
                usize::from(members > 1)
            }),
            weights: if members > 1 {
                vec![0.; classes]
            } else {
                Vec::with_capacity(if k > 1 { classes } else { 0 })
            },
            result: Vec::with_capacity(k),
        };
        Ok(Self {
            model,
            numeric: vec![0.; p.numeric_width()],
            levels: Vec::with_capacity(p.vocabularies.len()),
            scorer: Scorer {
                heads,
                members,
                work: vec![0.; p.model.width * 2],
                logits: vec![0.; p.schema.outputs()],
                sums: if members > 1 {
                    vec![0.; classes]
                } else {
                    Vec::new()
                },
                list,
                scale,
                k,
            },
        })
    }

    fn raw(&mut self, row: Row<'_>, number: usize) -> Result<&[ClassScore]> {
        self.numeric.fill(0.);
        self.model.encode_numeric(row, &mut self.numeric, number)?;
        if row.categorical.is_empty() {
            return self.scorer.score(Features::Dense(&self.numeric));
        }
        self.levels.clear();
        self.levels.extend(
            self.model
                .profile
                .category_indices(self.numeric.len(), row.categorical.iter().copied()),
        );
        self.scorer
            .score(Features::Mixed(&self.numeric, &self.levels))
    }

    /// Score a raw row in schema order. The best class comes first, with
    /// smaller class IDs winning ties. Probabilities refer to the complete
    /// distribution. The list length was set at session creation.
    pub fn top_classes(&mut self, row: Row<'_>) -> Result<&[ClassScore]> {
        self.model.profile.validate_batch(1)?;
        self.raw(row, 1)
    }

    /// Visit raw rows in schema order. Use the same batch limits as
    /// [`Predictor::top_classes_batch`]. Only active categorical channels
    /// enter the first layer, without a dense one-hot buffer.
    pub fn for_each(
        &mut self,
        rows: &[Row<'_>],
        mut emit: impl FnMut(usize, &[ClassScore]) -> Result<()>,
    ) -> Result<()> {
        self.model.profile.validate_batch(rows.len())?;
        for (i, &row) in rows.iter().enumerate() {
            emit(i, self.raw(row, i + 1)?)?;
        }
        Ok(())
    }

    /// Visit fitted dense inputs from [`Predictor::transform_batch`].
    /// Matching width cannot verify scales, feature order or category IDs.
    pub fn for_each_transformed(
        &mut self,
        inputs: &DenseMatrix,
        mut emit: impl FnMut(usize, &[ClassScore]) -> Result<()>,
    ) -> Result<()> {
        self.model.check_transformed(inputs)?;
        for (i, x) in inputs.rows().enumerate() {
            emit(i, self.scorer.score(Features::Dense(x))?)?;
        }
        Ok(())
    }

    /// Visit fitted CSR rows without densifying. All-zero rows are scored
    /// too. The same layout and limits as [`Predictor::predict_sparse`] apply.
    pub fn for_each_sparse(
        &mut self,
        inputs: &CsrMatrix,
        mut emit: impl FnMut(usize, &[ClassScore]) -> Result<()>,
    ) -> Result<()> {
        let rows = self.model.check_sparse(inputs)?;
        for i in 0..rows {
            emit(i, self.scorer.score(Features::Sparse(inputs.row(i)?))?)?;
        }
        Ok(())
    }

    /// Apply only the output head of **one** network. Use unmodified
    /// hidden vectors from this model, as in [`Predictor::predict_embeddings`].
    pub fn for_each_embedding(
        &mut self,
        vectors: &Embeddings,
        mut emit: impl FnMut(usize, &[ClassScore]) -> Result<()>,
    ) -> Result<()> {
        let s = &mut self.scorer;
        ensure!(s.members == 1, "embeddings require a single network");
        self.model.check_embeddings(vectors)?;
        let net = match &s.heads {
            Heads::Independent(heads) => heads[0].cpu().expect("checked CPU model"),
            #[cfg(not(feature = "torch"))]
            Heads::Shared(_) => unreachable!("multiple members"),
        };
        for (i, x) in vectors.rows().enumerate() {
            net.output(x, &mut s.logits)?;
            emit(i, s.list.select(&s.logits, s.k, s.scale))?;
        }
        Ok(())
    }

    /// Heap capacity in bytes for inputs, activations, kernel handles,
    /// probabilities, selection and the borrowed list. Excludes the inline
    /// session, model weights (including [packed copies](Self::packed_weight_bytes)), caller data
    /// and allocator overhead. This is not process peak RAM.
    pub fn buffer_bytes(&self) -> usize {
        let s = &self.scorer;
        let handles = match &s.heads {
            Heads::Independent(heads) => heads.capacity() * size_of::<Kernel<'_>>(),
            #[cfg(not(feature = "torch"))]
            Heads::Shared(_) => 0,
        };
        handles
            + (self.numeric.capacity() + s.work.capacity() + s.logits.capacity()) * size_of::<f32>()
            + (s.sums.capacity() + s.list.weights.capacity()) * size_of::<f64>()
            + (self.levels.capacity() + s.list.order.capacity()) * size_of::<usize>()
            + s.list.result.capacity() * size_of::<ClassScore>()
    }

    /// Additional `f32` weight and bias payload held for this session.
    /// Zero on native Rust and for already cached LibTorch CPU models.
    /// Overlapping sessions on the same predictor share this payload;
    /// it is released when the last packed caller finishes. Does not
    /// include allocation overhead or the model's original weights.
    pub fn packed_weight_bytes(&self) -> usize {
        #[cfg(not(feature = "torch"))]
        return 0;
        #[cfg(feature = "torch")]
        {
            let Heads::Independent(heads) = &self.scorer.heads;
            let copies = heads
                .iter()
                .filter(|h| matches!(h, Kernel::Packed(_)))
                .count();
            copies * self.model.profile.parameter_count() * size_of::<f32>()
        }
    }
}
