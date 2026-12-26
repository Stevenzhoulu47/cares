"""Deep baselines implemented in JAX (install the ``deep`` extra)."""
from __future__ import annotations

import numpy as np

try:
    import jax
    import jax.numpy as jnp
    import optax
except ImportError as exc:  # pragma: no cover
    raise ImportError("deep baselines require JAX and Optax: pip install 'cares-risk[deep]'") from exc

from .base import BaseDetector, causal_windows

__all__ = ["USADDetector", "LSTMNDTDetector", "TranADDetector", "TCNVAEDetector"]


def _glorot(key, shape):
    lim = np.sqrt(6.0 / (shape[0] + shape[1]))
    return jax.random.uniform(key, shape, minval=-lim, maxval=lim)


def _dense(key, n_in, n_out):
    return dict(W=_glorot(key, (n_in, n_out)), b=jnp.zeros(n_out))


def _apply(p, x):
    return x @ p['W'] + p['b']


def _batches(n, batch_size, rng):
    idx = rng.permutation(n)
    for i in range(0, n, batch_size):
        yield idx[i:i + batch_size]


def _minmax(X):
    lo, hi = X.min(0), X.max(0)
    rng = hi - lo
    rng[rng < 1e-9] = 1
    return lo, rng


# ------------------------------------------------------------------ USAD
class USADDetector(BaseDetector):
    """USAD (Audibert et al., KDD 2020): two adversarially trained auto-encoders sharing an encoder."""

    name = "USAD"

    def __init__(self, window=5, latent=40, epochs=20, batch_size=256, lr=1e-3, alpha=0.5, beta=0.5, seed=0,
                 max_train=40000):
        self.window, self.latent, self.epochs, self.batch_size, self.lr = window, latent, epochs, batch_size, lr
        self.alpha, self.beta, self.seed, self.max_train = alpha, beta, seed, max_train

    def _init(self, n_in):
        k = jax.random.split(jax.random.PRNGKey(self.seed), 9)
        h1, h2, z = max(n_in // 2, 8), max(n_in // 4, 8), self.latent
        enc = [_dense(k[0], n_in, h1), _dense(k[1], h1, h2), _dense(k[2], h2, z)]
        d1 = [_dense(k[3], z, h2), _dense(k[4], h2, h1), _dense(k[5], h1, n_in)]
        d2 = [_dense(k[6], z, h2), _dense(k[7], h2, h1), _dense(k[8], h1, n_in)]
        return dict(enc=enc, d1=d1, d2=d2)

    @staticmethod
    def _enc(p, x):
        for layer in p:
            x = jax.nn.relu(_apply(layer, x))
        return x

    @staticmethod
    def _dec(p, x):
        x = jax.nn.relu(_apply(p[0], x))
        x = jax.nn.relu(_apply(p[1], x))
        return jax.nn.sigmoid(_apply(p[2], x))

    def fit(self, X, mask=None):
        X = np.asarray(X, float)
        self.lo_, self.range_ = _minmax(X)
        W = causal_windows((X - self.lo_) / self.range_, self.window).reshape(len(X), -1)
        if mask is not None:
            W = W[mask]
        if len(W) > self.max_train:
            W = W[np.linspace(0, len(W) - 1, self.max_train).astype(int)]
        params = self._init(W.shape[1])
        opt1, opt2 = optax.adam(self.lr), optax.adam(self.lr)
        p1 = dict(enc=params['enc'], d1=params['d1'])
        p2 = dict(enc=params['enc'], d2=params['d2'])
        s1, s2 = opt1.init(p1), opt2.init(p2)
        enc, dec = self._enc, self._dec

        def loss1(p1, p2, x, n):
            w1 = dec(p1['d1'], enc(p1['enc'], x))
            w3 = dec(p2['d2'], enc(p1['enc'], w1))
            return (1 / n) * jnp.mean((x - w1) ** 2) + (1 - 1 / n) * jnp.mean((x - w3) ** 2)

        def loss2(p2, p1, x, n):
            w2 = dec(p2['d2'], enc(p2['enc'], x))
            w1 = dec(p1['d1'], enc(p1['enc'], x))
            w3 = dec(p2['d2'], enc(p2['enc'], w1))
            return (1 / n) * jnp.mean((x - w2) ** 2) - (1 - 1 / n) * jnp.mean((x - w3) ** 2)

        @jax.jit
        def step(p1, p2, s1, s2, x, n):
            g1 = jax.grad(loss1)(p1, p2, x, n)
            u1, s1 = opt1.update(g1, s1, p1)
            p1 = optax.apply_updates(p1, u1)
            p2 = dict(enc=p1['enc'], d2=p2['d2'])
            g2 = jax.grad(loss2)(p2, p1, x, n)
            u2, s2 = opt2.update(g2, s2, p2)
            p2 = optax.apply_updates(p2, u2)
            p1 = dict(enc=p2['enc'], d1=p1['d1'])
            return p1, p2, s1, s2

        rng = np.random.default_rng(self.seed)
        Wj = jnp.asarray(W, jnp.float32)
        for ep in range(1, self.epochs + 1):
            for b in _batches(len(W), self.batch_size, rng):
                p1, p2, s1, s2 = step(p1, p2, s1, s2, Wj[b], float(ep))
        self.params_ = (p1, p2)
        return self

    def score(self, X, context=None):
        X = np.asarray(X, float)
        p1, p2 = self.params_
        x = jnp.asarray(causal_windows((X - self.lo_) / self.range_, self.window).reshape(len(X), -1), jnp.float32)
        w1 = self._dec(p1['d1'], self._enc(p1['enc'], x))
        w3 = self._dec(p2['d2'], self._enc(p2['enc'], w1))
        e1, e3 = np.asarray((x - w1) ** 2), np.asarray((x - w3) ** 2)
        D = X.shape[1]
        last = slice((self.window - 1) * D, self.window * D)
        self.dim_scores_ = self.alpha * e1[:, last] + self.beta * e3[:, last]
        return self.alpha * e1.mean(1) + self.beta * e3.mean(1)


# ------------------------------------------------------------------ LSTM-NDT
class LSTMNDTDetector(BaseDetector):
    """LSTM one-step forecaster with EWMA-smoothed errors (Hundman et al., KDD 2018).

    :meth:`score` returns the smoothed errors; pair it with :func:`cares.thresholds.ndt_alarms` for
    the non-parametric dynamic thresholds of the original method.
    """

    name = "LSTM-NDT"

    def __init__(self, window=30, hidden=64, epochs=10, batch_size=128, lr=1e-3, seed=0, max_train=12000, span=30):
        self.window, self.hidden, self.epochs, self.batch_size, self.lr = window, hidden, epochs, batch_size, lr
        self.seed, self.max_train, self.span = seed, max_train, span

    def _init(self, D):
        k = jax.random.split(jax.random.PRNGKey(self.seed), 4)
        H = self.hidden
        return dict(Wx=_glorot(k[0], (D, 4 * H)), Wh=_glorot(k[1], (H, 4 * H)), b=jnp.zeros(4 * H), out=_dense(k[2], H, D))

    @staticmethod
    def _forward(p, x):
        H, B = p['Wh'].shape[0], x.shape[0]

        def cell(carry, xt):
            h, c = carry
            i, f, o, u = jnp.split(xt @ p['Wx'] + h @ p['Wh'] + p['b'], 4, axis=-1)
            c = jax.nn.sigmoid(f + 1.0) * c + jax.nn.sigmoid(i) * jnp.tanh(u)
            h = jax.nn.sigmoid(o) * jnp.tanh(c)
            return (h, c), None
        (h, _), _ = jax.lax.scan(cell, (jnp.zeros((B, H)), jnp.zeros((B, H))), jnp.swapaxes(x, 0, 1))
        return _apply(p['out'], h)

    def fit(self, X, mask=None):
        X = np.asarray(X, float)
        self.mean_, self.scale_ = X.mean(0), X.std(0)
        self.scale_[self.scale_ < 1e-8] = 1
        Wn = causal_windows((X - self.mean_) / self.scale_, self.window + 1)
        Xin, Y = Wn[:, :-1], Wn[:, -1]
        K = self.window
        sel = np.arange(K, len(Xin)) if mask is None else np.where(np.asarray(mask)[K:])[0] + K
        Xin, Y = Xin[sel], Y[sel]
        if len(Xin) > self.max_train:
            sel = np.linspace(0, len(Xin) - 1, self.max_train).astype(int)
            Xin, Y = Xin[sel], Y[sel]
        p = self._init(X.shape[1])
        opt = optax.adam(self.lr)
        s = opt.init(p)
        fwd = self._forward

        @jax.jit
        def step(p, s, x, y):
            _, g = jax.value_and_grad(lambda p: jnp.mean((fwd(p, x) - y) ** 2))(p)
            u, s = opt.update(g, s, p)
            return optax.apply_updates(p, u), s
        rng = np.random.default_rng(self.seed)
        Xj, Yj = jnp.asarray(Xin, jnp.float32), jnp.asarray(Y, jnp.float32)
        for _ in range(self.epochs):
            for b in _batches(len(Xin), self.batch_size, rng):
                p, s = step(p, s, Xj[b], Yj[b])
        self.params_ = p
        self._fwd = jax.jit(fwd)
        self._store_context(X)
        return self

    def score(self, X, context=None):
        X = np.asarray(X, float)
        K = self.window
        Xa = np.concatenate([self._context(context)[-K:], X], 0)
        Wn = causal_windows((Xa - self.mean_) / self.scale_, K + 1)[K:]
        pred = np.concatenate([np.asarray(self._fwd(self.params_, jnp.asarray(Wn[i:i + 4096, :-1], jnp.float32)))
                               for i in range(0, len(Wn), 4096)], 0)
        E = np.abs(pred - Wn[:, -1])
        self.dim_scores_ = E
        e = E.mean(1)
        a = 2 / (self.span + 1)
        s, acc = np.empty_like(e), e[0]
        for i, v in enumerate(e):
            acc = a * v + (1 - a) * acc
            s[i] = acc
        return s


# ------------------------------------------------------------------ TranAD
class TranADDetector(BaseDetector):
    """TranAD (Tuli et al., PVLDB 2022): transformer encoder with two decoders, focus-score
    self-conditioning and two-phase training. The phase-2 reconstruction error is the score."""

    name = "TranAD"

    def __init__(self, window=10, epochs=5, batch_size=128, lr=1e-3, heads=None, seed=0, max_train=20000):
        self.window, self.epochs, self.batch_size, self.lr = window, epochs, batch_size, lr
        self.heads, self.seed, self.max_train = heads, seed, max_train

    def _init(self, D):
        dm = 2 * D
        ks = iter(jax.random.split(jax.random.PRNGKey(self.seed), 64))

        def attn():
            return dict(q=_dense(next(ks), dm, dm), k=_dense(next(ks), dm, dm), v=_dense(next(ks), dm, dm),
                        o=_dense(next(ks), dm, dm))

        def ff():
            return dict(a=_dense(next(ks), dm, 16), b=_dense(next(ks), 16, dm))
        enc = dict(sa=attn(), ff=ff())
        dec1 = dict(sa=attn(), ca=attn(), ff=ff())
        dec2 = dict(sa=attn(), ca=attn(), ff=ff())
        return dict(enc=enc, dec1=dec1, dec2=dec2, fcn=_dense(next(ks), dm, D))

    def _mha(self, p, q, k, v):
        B, Tq, dm = q.shape
        H = self._heads
        dh = dm // H
        Q = _apply(p['q'], q).reshape(B, Tq, H, dh)
        Kk = _apply(p['k'], k).reshape(B, k.shape[1], H, dh)
        V = _apply(p['v'], v).reshape(B, v.shape[1], H, dh)
        a = jax.nn.softmax(jnp.einsum('bqhd,bkhd->bhqk', Q, Kk) / jnp.sqrt(dh), -1)
        return _apply(p['o'], jnp.einsum('bhqk,bkhd->bqhd', a, V).reshape(B, Tq, dm))

    @staticmethod
    def _ff(p, x):
        return _apply(p['b'], jax.nn.leaky_relu(_apply(p['a'], x)))

    @staticmethod
    def _positional(T, dm):
        pos, i = np.arange(T)[:, None], np.arange(dm)[None]
        ang = pos / np.power(10000, (2 * (i // 2)) / dm)
        return jnp.asarray(np.where(i % 2 == 0, np.sin(ang), np.cos(ang)), jnp.float32)

    def _encode(self, p, src, c, tgt):
        x = jnp.concatenate([src, c], -1) * jnp.sqrt(src.shape[-1])
        x = x + self._pe[None]
        x = x + self._mha(p['enc']['sa'], x, x, x)
        return x + self._ff(p['enc']['ff'], x), jnp.concatenate([tgt, tgt], -1)

    def _decode(self, pd, t, mem):
        t = t + self._mha(pd['sa'], t, t, t)
        t = t + self._mha(pd['ca'], t, mem, mem)
        return t + self._ff(pd['ff'], t)

    def _forward(self, p, src, tgt):
        mem, t = self._encode(p, src, jnp.zeros_like(src), tgt)
        x1 = jax.nn.sigmoid(_apply(p['fcn'], self._decode(p['dec1'], t, mem)))
        c = jnp.broadcast_to((x1 - src[:, -1:, :]) ** 2, src.shape)
        mem, t = self._encode(p, src, c, tgt)
        x2 = jax.nn.sigmoid(_apply(p['fcn'], self._decode(p['dec2'], t, mem)))
        return x1, x2

    def fit(self, X, mask=None):
        X = np.asarray(X, float)
        self.lo_, self.range_ = _minmax(X)
        D = X.shape[1]
        self._heads = self.heads or D
        self._pe = self._positional(self.window, 2 * D)
        W = causal_windows((X - self.lo_) / self.range_, self.window)
        if mask is not None:
            W = W[mask]
        if len(W) > self.max_train:
            W = W[np.linspace(0, len(W) - 1, self.max_train).astype(int)]
        p = self._init(D)
        opt = optax.adamw(self.lr, weight_decay=1e-5)
        s = opt.init(p)
        fwd = self._forward

        def loss(p, w, n):
            tgt = w[:, -1:, :]
            x1, x2 = fwd(p, w, tgt)
            return (1 / n) * jnp.mean((x1 - tgt) ** 2) + (1 - 1 / n) * jnp.mean((x2 - tgt) ** 2)

        @jax.jit
        def step(p, s, w, n):
            g = jax.grad(loss)(p, w, n)
            u, s = opt.update(g, s, p)
            return optax.apply_updates(p, u), s
        rng = np.random.default_rng(self.seed)
        Wj = jnp.asarray(W, jnp.float32)
        for ep in range(1, self.epochs + 1):
            for b in _batches(len(W), self.batch_size, rng):
                p, s = step(p, s, Wj[b], float(ep))
        self.params_ = p
        self._fwd = jax.jit(fwd)
        return self

    def score(self, X, context=None):
        X = np.asarray(X, float)
        W = causal_windows((X - self.lo_) / self.range_, self.window)
        outs = []
        for i in range(0, len(W), 2048):
            w = jnp.asarray(W[i:i + 2048], jnp.float32)
            _, x2 = self._fwd(self.params_, w, w[:, -1:, :])
            outs.append((np.asarray(x2[:, 0]) - np.asarray(w[:, -1, :])) ** 2)
        E = np.concatenate(outs, 0)
        self.dim_scores_ = E
        return E.mean(1)


# ------------------------------------------------------------------ TCN-VAE-EVT
class TCNVAEDetector(BaseDetector):
    """Dual-channel detector adapted from Xing et al. (Sensors 2025).

    A variational auto-encoder reconstructs the most recent ``vae_window`` steps and a dilated causal
    temporal convolutional network predicts the latent mean of the auto-encoder at time ``t`` from the
    preceding ``window`` steps. The score is ``omega * ||x_t - xhat_t||^2 + (1 - omega) * ||h_t - hhat_t||^2``
    with both terms scaled by their training means; the original method pairs it with a generalised
    Pareto threshold (:func:`cares.thresholds.spot_alarms`).
    """

    name = "TCN-VAE-EVT"

    def __init__(self, window=32, vae_window=5, latent=16, channels=32, dilations=(1, 2, 4, 8), kernel=3, hidden=128,
                 epochs=10, batch_size=256, lr=1e-3, beta_kl=0.01, lam=1.0, omega=0.5, max_train=20000, seed=0):
        self.window, self.vae_window, self.latent, self.channels = window, vae_window, latent, channels
        self.dilations, self.kernel, self.hidden, self.epochs = tuple(dilations), kernel, hidden, epochs
        self.batch_size, self.lr, self.beta_kl, self.lam = batch_size, lr, beta_kl, lam
        self.omega, self.max_train, self.seed = omega, max_train, seed

    def _init(self, D):
        ks = iter(jax.random.split(jax.random.PRNGKey(self.seed), 32))
        wd, H, z, C = self.vae_window * D, self.hidden, self.latent, self.channels
        enc = dict(l1=_dense(next(ks), wd, H), l2=_dense(next(ks), H, H), mu=_dense(next(ks), H, z), lv=_dense(next(ks), H, z))
        dec = dict(l1=_dense(next(ks), z, H), l2=_dense(next(ks), H, H), out=_dense(next(ks), H, wd))
        blocks = []
        for _ in self.dilations:
            lim = np.sqrt(6.0 / (self.kernel * C + C))
            blocks.append(dict(w1=jax.random.uniform(next(ks), (self.kernel, C, C), minval=-lim, maxval=lim), b1=jnp.zeros(C),
                               w2=jax.random.uniform(next(ks), (self.kernel, C, C), minval=-lim, maxval=lim), b2=jnp.zeros(C)))
        tcn = dict(inp=_dense(next(ks), D, C), blocks=blocks, out=_dense(next(ks), C, z))
        return dict(enc=enc, dec=dec, tcn=tcn)

    def _conv(self, x, W, b, d):
        T = x.shape[1]
        pad = (self.kernel - 1) * d
        xp = jnp.pad(x, ((0, 0), (pad, 0), (0, 0)))
        y = b
        for i in range(self.kernel):
            st = pad - i * d
            y = y + xp[:, st:st + T] @ W[i]
        return y

    def _tcn(self, p, past):
        h = _apply(p['inp'], past)
        for blk, d in zip(p['blocks'], self.dilations):
            u = jax.nn.relu(self._conv(h, blk['w1'], blk['b1'], d))
            h = jax.nn.relu(h + self._conv(u, blk['w2'], blk['b2'], d))
        return _apply(p['out'], h[:, -1])

    def _vae(self, p, win, key=None):
        h = jax.nn.relu(_apply(p['enc']['l1'], win))
        h = jax.nn.relu(_apply(p['enc']['l2'], h))
        mu, lv = _apply(p['enc']['mu'], h), jnp.clip(_apply(p['enc']['lv'], h), -8, 8)
        zz = mu if key is None else mu + jnp.exp(0.5 * lv) * jax.random.normal(key, mu.shape)
        g = jax.nn.relu(_apply(p['dec']['l1'], zz))
        g = jax.nn.relu(_apply(p['dec']['l2'], g))
        return jax.nn.sigmoid(_apply(p['dec']['out'], g)), mu, lv

    def _gather(self, Z, ends):
        g = Z[ends[:, None] + np.arange(self.window + 1)[None]]
        return g[:, :self.window], g[:, self.window + 1 - self.vae_window:].reshape(len(ends), -1)

    def _padded(self, X):
        Zs = (X - self.lo_) / self.range_
        return np.concatenate([np.repeat(Zs[:1], self.window, 0), Zs], 0).astype(np.float32)

    def fit(self, X, mask=None):
        X = np.asarray(X, float)
        self.lo_, self.range_ = _minmax(X)
        Z = self._padded(X)
        ends = np.arange(len(X))
        if mask is not None:
            ends = ends[np.asarray(mask, bool)]
        ends = ends[ends >= self.window]
        if len(ends) > self.max_train:
            ends = ends[np.linspace(0, len(ends) - 1, self.max_train).astype(int)]
        D = X.shape[1]
        p = self._init(D)
        opt = optax.adam(self.lr)
        s = opt.init(p)
        wd = self.vae_window * D

        def loss(p, past, win, key):
            xh, mu, lv = self._vae(p, win, key)
            rec = jnp.mean((win - xh) ** 2)
            kl = jnp.mean(-0.5 * jnp.sum(1 + lv - mu ** 2 - jnp.exp(lv), 1)) / wd
            lat = jnp.mean((jax.lax.stop_gradient(mu) - self._tcn(p['tcn'], past)) ** 2)
            return rec + self.beta_kl * kl + self.lam * lat

        @jax.jit
        def step(p, s, past, win, key):
            g = jax.grad(loss)(p, past, win, key)
            u, s = opt.update(g, s, p)
            return optax.apply_updates(p, u), s
        rng, key = np.random.default_rng(self.seed), jax.random.PRNGKey(self.seed + 1)
        for _ in range(self.epochs):
            for b in _batches(len(ends), self.batch_size, rng):
                past, win = self._gather(Z, ends[b])
                key, sub = jax.random.split(key)
                p, s = step(p, s, jnp.asarray(past), jnp.asarray(win), sub)
        self.params_ = p
        self._fwd = jax.jit(lambda p, past, win: (self._vae(p, win)[0], self._vae(p, win)[1], self._tcn(p['tcn'], past)))
        er, el, _ = self._raw(Z, ends)
        self.rec_mean_, self.lat_mean_ = float(er.mean()) + 1e-12, float(el.mean()) + 1e-12
        self._store_context(X)
        return self

    def _raw(self, Z, ends):
        D = Z.shape[1]
        ER, EL, DIM = [], [], []
        for i in range(0, len(ends), 4096):
            past, win = self._gather(Z, ends[i:i + 4096])
            xh, mu, hh = self._fwd(self.params_, jnp.asarray(past), jnp.asarray(win))
            last = np.asarray(xh)[:, -D:] - win[:, -D:]
            DIM.append(last ** 2)
            ER.append((last ** 2).mean(1))
            EL.append(np.asarray((mu - hh) ** 2).mean(1))
        return np.concatenate(ER), np.concatenate(EL), np.concatenate(DIM)

    def score(self, X, context=None):
        X = np.asarray(X, float)
        Xa = np.concatenate([self._context(context)[-self.window:], X], 0)
        er, el, dim = self._raw(self._padded(Xa), np.arange(len(Xa))[-len(X):])
        self.dim_scores_ = dim
        return self.omega * er / self.rec_mean_ + (1 - self.omega) * el / self.lat_mean_
