import torch

from ..dataset_preparation.dataset import NORMALIZED_WEATHER_COLUMNS, SERIES_COLUMNS
from .dataset import LIVE_SERIES_ACRAS2


class BinaryClassificationHelicopterModel(torch.nn.Module):
    def __init__(
        self,
        series: tuple[str, ...] = LIVE_SERIES_ACRAS2,
        conv_channels: tuple[int, ...] = (16, 32, 32),
        kernel_sizes: tuple[int, ...] = (49, 5, 3),
        pooled_bins: int = 4,
        history_seconds: int = 60,
        label_seconds: int = 15,
        offset_seconds: int = 0,
        single_token_encoder_input_output_d: int = 64,
        n_heads: int = 4,
        n_layers: int = 1,
        ff_multiplier: int = 2,
        dropout: float = 0.3,
        weather_hidden: int = 64,
    ):
        super().__init__()

        self._validate_input_arguments(
            series=series,
            conv_channels=conv_channels,
            kernel_sizes=kernel_sizes,
            pooled_bins=pooled_bins,
            history_seconds=history_seconds,
            label_seconds=label_seconds,
            offset_seconds=offset_seconds,
            single_token_encoder_input_output_d=single_token_encoder_input_output_d,
            n_heads=n_heads,
            n_layers=n_layers,
            ff_multiplier=ff_multiplier,
            dropout=dropout,
            weather_hidden=weather_hidden,
        )
        self.history_seconds = int(history_seconds)

        # Which tokens the decision is pooled over. `window_seconds` is not a
        # free hyperparameter: 15 s is the travel time from the edge of the
        # 5 km ball (5000 / 343 = 14.6 s, rounded up), so these are exactly the
        # seconds in which a target at maximum range could still be audible.
        # The label is already expressed in arrival time, which is why
        # `offset_seconds` is 0 -- but the builder supports an offset, and a
        # hardcoded `[-15:]` would then pool the wrong seconds and still train.
        self.label_seconds = int(label_seconds)
        self.offset_seconds = int(offset_seconds)

        # Token i holds second `n - (t-1) + i`, so second `n` is token `t-1`.
        # The label covers `[n-o-d, n-o]` *inclusive* -- `_label_moments` marks
        # `d+1` moments per event, "the plus signs are the definition's minus
        # signs rearranged" -- so:
        #
        #     second n-o     -> token t-1-o       -> slice end   t-o
        #     second n-o-d   -> token t-1-o-d     -> slice start t-1-o-d
        #
        # which is d+1 = 16 tokens by default, not 15. Neither bound assumes
        # t = o+d; `t > o+d` is the labeller's own constraint, and it is exactly
        # what keeps `label_start` from going negative.
        self.label_end = self.history_seconds - self.offset_seconds
        self.label_start = self.label_end - self.label_seconds - 1
        # Width of one token: what the projection *outputs* and what the
        # transformer takes *in*. torch calls it `d_model`, and the two names
        # meet at the `TransformerEncoderLayer(d_model=...)` call.
        #
        # Not to be confused with what the projection itself reads, which is
        # `self.token_width` (conv_channels[-1] x pooled_bins x len(series) =
        # 1024 by default).
        self.token_transformer_input_output_d = int(single_token_encoder_input_output_d)
        self.series = tuple(series)

        # Where each series sits in a 1451-wide frame, so `forward` can slice it
        # out: `x[..., self.columns[name]]`. These are not constructor arguments
        # because they are not free -- the offsets are fixed by the order the
        # builder writes the series in, and `SERIES_COLUMNS` is that order
        # accumulated. Taking them as parameters would let a caller pass offsets
        # that disagree with the bytes on disk, which would read a spectrogram
        # as an azimuth profile and still run.
        self.columns = {name: SERIES_COLUMNS[name] for name in self.series}

        # One trunk per series, keyed by the series name. Separate trunks because
        # the bin axes are physically unrelated: 0.95 Hz per bin in lf, 0.2 Hz
        # in vlf, 2 degrees in azimuth and elevation. One shared trunk would be
        # learning a single filter shape for four different axes.
        self.convs = torch.nn.ModuleDict(
            {
                name: self.conv_layers(
                    channels=conv_channels,
                    kernel_sizes=kernel_sizes,
                    pooled_bins=pooled_bins,
                    # Circular padding on azimuth only: bin 179 is 358 degrees
                    # and neighbours bin 0, so a source due north straddles the
                    # array ends and zero padding would cut it in half.
                    # Elevation does not wrap -- the horizon is not adjacent to
                    # the zenith -- and neither do the spectrograms, so those
                    # get `replicate`, which treats a band edge as a band edge
                    # rather than as a drop to silence.
                    padding_mode="circular" if "Azimuth" in name else "replicate",
                )
                for name in self.series
            }
        )

        # What one second of one series becomes, and what the `len(series)`
        # trunks concatenate to: the width the token projection has to accept.
        self.features_per_series = conv_channels[-1] * pooled_bins
        self.token_width = self.features_per_series * len(self.series)

        self.to_tokens_projector = self.token_projector(
            in_features=self.token_width,
            out_features=self.token_transformer_input_output_d,
        )

        # Learned position per second, added to the token before the encoder.
        # Without it the model cannot tell the 60 seconds apart at all:
        # self-attention sees an unordered *set*, so permuting the seconds
        # permutes the outputs and changes nothing else. Measured, not assumed.
        #
        # Learned rather than sinusoidal because the axis is 60 fixed slots whose
        # meaning is "seconds before the label", and whether the end of the
        # window matters more than the start is a thing to learn, not to assume.
        #
        # std 0.02 so the positions start small beside the LayerNormed tokens:
        # position should bias attention, not dominate what the token says.
        self.positions = torch.nn.Parameter(
            torch.zeros(1, self.history_seconds, self.token_transformer_input_output_d)
        )
        torch.nn.init.trunc_normal_(self.positions, std=0.02)

        self.transformer = self.transformer_layers(
            d=self.token_transformer_input_output_d,
            n_heads=n_heads,
            n_layers=n_layers,
            ff_multiplier=ff_multiplier,
            dropout=dropout,
        )

        # +1 for `weather_missing`: standardising a NaN puts it at the training
        # mean, which makes "average conditions" and "the meteo endpoint
        # returned nothing" identical without the flag. The build has real gaps
        # of the second kind.
        self.weather = self.weather_layers(
            in_features=len(NORMALIZED_WEATHER_COLUMNS) + 1,
            hidden_features=weather_hidden,
            # Not a parameter: the gate multiplies the pooled vector
            # element-wise, so this width is forced to the token width. Letting
            # a caller choose it only allows choosing wrong -- `pooled * gamma`
            # raises on any other value.
            out_features=self.token_transformer_input_output_d,
        )

        self.head = torch.nn.Linear(self.token_transformer_input_output_d, 1)

    def _validate_input_arguments(
        self,
        series: tuple[str, ...],
        conv_channels: tuple[int, ...],
        kernel_sizes: tuple[int, ...],
        pooled_bins: int,
        history_seconds: int,
        label_seconds: int,
        offset_seconds: int,
        single_token_encoder_input_output_d: int,
        n_heads: int,
        n_layers: int,
        ff_multiplier: int,
        dropout: float,
        weather_hidden: int,
    ) -> None:
        """Refuse a configuration that would build but not mean anything.

        `series` is a parameter rather than a constant because which series are
        usable is a property of the *station*: `vlfAzimuth` and `vlfElevation`
        come back identically zero from ACRAS2-8, while ACRAS1-8 returns real
        values for both. The default is this project's station; a second one
        passes its own list instead of needing this class edited. So the names
        have to be checked, because a typo would otherwise be a KeyError deep in
        the frame slicing rather than a message here.
        """
        unknown = [name for name in series if name not in SERIES_COLUMNS]
        if unknown:
            raise ValueError(
                f"unknown series {unknown}; a frame holds {tuple(SERIES_COLUMNS)}"
            )
        if not series:
            raise ValueError("at least one series is needed")
        if len(set(series)) != len(series):
            raise ValueError(f"series repeats a name: {series}")

        # `zip` in `conv_layers` would silently truncate to the shorter of the
        # two, building a 2-level trunk from a 3-channel spec without a word.
        if len(conv_channels) != len(kernel_sizes):
            raise ValueError(
                f"conv_channels has {len(conv_channels)} levels but kernel_sizes "
                f"has {len(kernel_sizes)}: {conv_channels} vs {kernel_sizes}"
            )
        if not conv_channels:
            raise ValueError("at least one conv level is needed")

        # Only positivity is checked on the sizes. An even kernel is allowed: it
        # merely offsets the receptive field half a bin, measured, and torch
        # builds it. Circular padding does cap at one wrap -- `kernel // 2 <=
        # bins`, so 361 on the 180-bin azimuth series -- but no kernel anyone
        # would pass comes near that, and a check that cannot fire reads as
        # though it were protecting something.
        # The labeller's own rule, restated: the audio covers seconds
        # `n-(t-1)..n` and the label covers `n-o-d..n-o`, so the label fits
        # inside the audio exactly when `t-1 >= o+d`. Not a safety margin --
        # t=16, d=15, o=0 is the tight case where the two spans coincide.
        if history_seconds <= offset_seconds + label_seconds:
            raise ValueError(
                f"history_seconds (t={history_seconds}) must exceed offset + label "
                f"(o+d={offset_seconds + label_seconds}), or the label depends on "
                f"sound outside the model's input window"
            )

        # nhead must divide d_model: each head gets d_model/nhead of it.
        if single_token_encoder_input_output_d % n_heads:
            raise ValueError(
                f"n_heads ({n_heads}) must divide the token width "
                f"({single_token_encoder_input_output_d}); "
                f"{single_token_encoder_input_output_d} allows "
                f"{[h for h in (1,2,3,4,6,8,12,16) if single_token_encoder_input_output_d % h == 0]}"
            )
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")
        if offset_seconds < 0:
            raise ValueError("offset_seconds must not be negative; the window looks back")

        sizes = (
            [("pooled_bins", pooled_bins),
             ("history_seconds", history_seconds),
             ("label_seconds", label_seconds),
             ("n_heads", n_heads),
             ("n_layers", n_layers),
             ("ff_multiplier", ff_multiplier),
             ("single_token_encoder_input_output_d", single_token_encoder_input_output_d),
             ("weather_hidden", weather_hidden)]
            + [(f"conv_channels[{i}]", v) for i, v in enumerate(conv_channels)]
            + [(f"kernel_sizes[{i}]", v) for i, v in enumerate(kernel_sizes)]
        )
        for name, value in sizes:
            if value < 1:
                raise ValueError(f"{name} must be at least 1, got {value}")

    def conv_layers(
        self,
        channels: tuple[int, ...],
        kernel_sizes: tuple[int, ...],
        pooled_bins: int,
        padding_mode: str,
    ) -> torch.nn.Sequential:
        """One series' trunk: conv/GELU per level, then pool the bin axis.

        Runs over the *bin* axis, one second at a time -- neighbouring bins are
        neighbouring frequencies, so a kernel there is a filter shape. Time is
        not convolved here; that is the sequence model's job, and the same trunk
        is applied to all `t` seconds so that "what a helicopter looks like" is
        learned once rather than once per position in the window.

        Kernels decrease (49, 5, 3) because reach gets cheaper with depth: a
        stride-2 level multiplies everything above it, so a k=3 at level three
        adds (3-1)x4 = 8 bins of reach for 3 weights, where a k=49 there would
        add 192 bins for 200,704. The wide kernel only earns its price at level
        one, on raw full-resolution bins. 49 was chosen to span several rotor
        harmonics: blade-pass frequencies run 10-25 Hz, so harmonics sit 11-26
        bins apart in lf, and the resulting 65-bin field covers three or four of
        them -- enough to see *evenly spaced* peaks rather than one peak.

        The GELU has to sit between conv and pool. Average pooling is linear and
        so is the projection after it, so without a nonlinearity in between the
        whole trunk collapses to a single matrix.

        `AdaptiveAvgPool1d` is what lets one signature serve an 801-bin
        spectrogram and a 45-bin elevation profile: the output width is fixed, so
        the bin count only changes how much each output summarises. Pooling to a
        few bins rather than one keeps a coarse sense of *where* in the band the
        energy is, which matters here -- the measured positive-vs-negative
        contrast is concentrated in 300-700 Hz, not spread across the spectrum.
        """
        layers: list[torch.nn.Module] = []
        in_channels = 1
        for out_channels, kernel_size in zip(channels, kernel_sizes):
            layers += [
                torch.nn.Conv1d(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=kernel_size,
                    stride=2,
                    padding=kernel_size // 2,
                    padding_mode=padding_mode,
                ),
                torch.nn.GELU(),
            ]
            in_channels = out_channels
        layers.append(torch.nn.AdaptiveAvgPool1d(pooled_bins))
        return torch.nn.Sequential(*layers)

    def transformer_layers(
        self,
        d: int,
        n_heads: int,
        n_layers: int,
        ff_multiplier: int,
        dropout: float,
    ) -> torch.nn.TransformerEncoder:
        """Attention over the `t` seconds. `(B, t, d)` in, `(B, t, d)` out.

        This is the only component that moves information *between* seconds.
        Everything else -- the conv trunks, the token projection, each layer's
        feed-forward block -- is applied position-wise with shared weights and
        cannot see across the window.

        `n_heads` splits the attention into independent patterns. Not a slice of
        the token: the projection is the full `d x d`, and only its output is
        viewed as `n_heads x (d / n_heads)`, so every head reads every feature
        and they differentiate by what they learn to attend to. The parameter
        count is identical for any head count -- 1 head and 8 heads both cost
        148,224 at d=192 -- so the choice is purely "how many patterns, each how
        wide". 4 x 48 over 6 x 32 because at this size fewer, wider heads beat
        many narrow ones.

        `norm_first=True` puts the LayerNorm before each sublayer rather than
        after. Post-norm transformers need a learning-rate warmup to train at
        all; pre-norm ones do not, which is one fewer thing to tune.

        No final norm (`TransformerEncoder(norm=None)`, the default), on purpose.
        Pre-norm leaves the residual stream unnormalised, which is exactly what
        preserves per-token magnitude through to the pooling -- and the measured
        signal is substantially a +24 dB level shift. The cost is that output
        scale grows with depth; at 3 layers that is mild. If training turns out
        unstable, a final `LayerNorm(d)` is the fix, at the price of discarding
        loudness. Same trade as in `token_encoder`.
        """
        layer = torch.nn.TransformerEncoderLayer(
            d_model=d,
            nhead=n_heads,
            dim_feedforward=d * ff_multiplier,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        return torch.nn.TransformerEncoder(layer, num_layers=n_layers)

    def token_projector(self, in_features: int, out_features: int) -> torch.nn.Sequential:
        """Trunk features for one second -> one token for the transformer.

        The trunk outputs are already a per-second representation, so this is
        not making tokens out of nothing. It does two things:

        **Sets the model width.** `in_features` is an accident of the trunk
        (`conv_channels[-1] x pooled_bins x len(series)` = 1024 by default),
        while the transformer's width is a free choice. Feeding 1024 straight in
        costs 25.2M parameters across three encoder layers against 412k training
        rows; projecting to 192 first costs 197k and brings the encoder to 1.1M.

        **Mixes the series for the first time.** The four trunks are deliberately
        separate, so the concatenation is four blocks that have never interacted.
        Note this is *not* a job only a projection can do -- each encoder layer's
        feed-forward block also mixes features within a token. The projection
        just does it once, cheaply, before the expensive part.

        No LayerNorm here, deliberately. LayerNorm removes a token's magnitude
        entirely -- two tokens 16x apart come out identical -- and the measured
        positive-vs-negative signal is substantially a +24 dB *level* shift in
        300-700 Hz. The encoder's own LayerNorms are safe because `norm_first`
        applies them to each sublayer's input while the residual stream keeps its
        magnitude; one placed here would discard loudness before that stream
        exists. Add `torch.nn.LayerNorm(out_features)` back if the token scale
        turns out to need controlling, and check the positional init alongside.
        """
        return torch.nn.Sequential(torch.nn.Linear(in_features, out_features))

    def weather_layers(
        self, in_features: int, hidden_features: int, out_features: int
    ) -> torch.nn.Sequential:
        """Linear -> activation -> Linear over the static weather vector.

        Linear rather than conv because weather has no axis to slide along: it
        is 13 unrelated scalars plus a flag, not a spectrum. One hidden layer is
        enough for what it has to learn -- a smooth gain from a handful of
        inputs -- and GELU rather than ReLU so the gain stays differentiable
        near zero instead of hard-switching off.
        """
        return torch.nn.Sequential(
            torch.nn.Linear(in_features, hidden_features),
            torch.nn.GELU(),
            torch.nn.Linear(hidden_features, out_features),
        )

    def forward(self, x):
        """
         1. a = x["x"] is (B, 60, 1451), already float32 and normalised.
          2. For each name in self.series, slice a[..., self.columns[name]], giving (B, 60, W). W is 801, 180, 45 or 200.
          3. Fold time into the batch: .reshape(B*60, 1, W). Use reshape, not view, because the slice isn't contiguous. This is what makes the 60 seconds share one trunk. Each second is just another sample as far as Conv1d is
             concerned.
          4. Run self.convs[name] to get (B*60, C, pooled_bins), then .flatten(1) to get (B*60, C*pooled), which is features_per_series.
          5. Unfold with .reshape(B, 60, features_per_series).
          6. torch.cat(per_series, dim=-1) gives (B, 60, token_width). The concatenation order doesn't matter as long as it's the same every time.
          7. self.to_tokens_projector(...) gives (B, 60, d).
          8. Add self.positions (broadcasts over B), then self.transformer(...) gives (B, 60, d).
          9. Pool over only the label window, tokens[:, self.label_start:self.label_end], with a max over dim 1, giving (B, d). That's why label_start/label_end exist. Pooling all 60 would dilute the signal with seconds that
             can't matter.

        :param x: the batch vector (B,t,dict)
        :return:
        """

        B, T, F = x["x"].shape

        weather_pass = self.weather(torch.cat([x["weather"], x["weather_missing"].unsqueeze(1)], dim=1)) # (B, weather_out)

        a = x["x"] # (B, t, 1451) where B = batch_size, t = history seconds, 1451 the concatenated series vector

        #names vector sliced

        convolutions_dict_vector = {f"{name}": a[:,:,slicer] for name, slicer in self.columns.items()} #take the part that belongs in each conv

        #run each of them through the convolutions

        convolution_result_flattened = {f"{name}": self.convs[name](vector.reshape(B*T,1, vector.shape[-1])).flatten(1) for  (name, vector) in  convolutions_dict_vector.items()}
        #this returns for each series a (B*60, C, pooled_bins) vector then we flatten to get (B*60, C * pooled) where C * pooled = feature_series

        convolution_result_unfolded = {f"{name}": vector.reshape(B, T, self.features_per_series) for (name, vector) in convolution_result_flattened.items()}

        #now concatenate the per series feature into one array to get the total token width of all the series
        sound_vector = torch.cat([convolution_result_unfolded[name] for name in self.columns.keys()], dim=-1)
        #now we have a (B,T, token_width) vector

        #pass it via the token projector, plus add the positions because transformers need positional info
        token_vector = self.to_tokens_projector(sound_vector) + self.positions #(we have a (B,T,tokenizer_output_dim) vector

        transformed_vector = self.transformer(token_vector) # (B,60, tokenizer_output_dim, transformer goes from d -> d)

        # Max rather than mean: each feature keeps its strongest second, so a short clear moment is not averaged away.
        pooled_vector = transformed_vector[:, self.label_start:self.label_end].amax(dim=1) #(B, tokenizer_output_dim)

        #now do the dot product between the pooled vector and the


        fused = pooled_vector * (1 + weather_pass)

        logit = self.head(fused)

        return logit.reshape((B,))




