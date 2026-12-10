"""Philox4x32-10 addressing (FGN sampler v2), pure Python."""

from operator import index

COORDINATE_LIMIT = 1 << 40
MAX_DIMENSION = 1 << 16
MAX_RANK = 1 << 16
_U32 = (1 << 32) - 1

SCALAR_MARK, SCALAR_SIGN = 1, 2
QFGN_MARK, QFGN_PHASE, QFGN_MIXER = 21, 22, 23
QFGN_HOPF_EXTRA_DOMAIN = 64
OCTONION_SIGN, OCTONION_MARK = 40, 41


def philox4x32_10(counter, key):
    """Random123 Philox4x32-10 permutation of four u32 words."""
    c0, c1, c2, c3 = counter
    k0, k1 = key
    for _ in range(10):
        p0 = 0xD2511F53 * c0
        p1 = 0xCD9E8D57 * c2
        c0, c1 = (p1 >> 32) ^ c1 ^ k0, p1 & _U32
        c2, c3 = (p0 >> 32) ^ c3 ^ k1, p0 & _U32
        k0 = (k0 + 0x9E3779B9) & _U32
        k1 = (k1 + 0xBB67AE85) & _U32
    return c0, c1, c2, c3


def sampler_counter(domain, rank, axis, k):
    domain, rank, axis, k = map(index, (domain, rank, axis, k))
    if not 0 <= domain < 256 or not 0 <= rank < (1 << 24) or not 0 <= axis <= _U32:
        raise ValueError("sampler domain, rank, or axis out of range")
    if not -(1 << 63) <= k < (1 << 63):
        raise ValueError("sampler knot must be a signed 64-bit integer")
    return k & _U32, (k >> 32) & _U32, axis, (domain << 24) | rank


def check_seed(seed):
    seed = index(seed)
    if not 0 <= seed < 1 << 64:
        raise ValueError("seed must be an unsigned 64-bit integer")
    return seed


def sample_words(seed, domain, rank, axis, k):
    """Low and high u64 lanes of the block at a packed address."""
    seed = check_seed(seed)
    key = (seed & _U32, seed >> 32)
    c0, c1, c2, c3 = philox4x32_10(sampler_counter(domain, rank, axis, k), key)
    return c0 | (c1 << 32), c2 | (c3 << 32)


def sample_word(seed, domain, rank, axis, k, lane=0):
    return sample_words(seed, domain, rank, axis, k)[lane]


def check_parameters(seed, n, rank=1):
    check_seed(seed)
    if not 1 <= n <= MAX_DIMENSION or not 1 <= index(rank) <= MAX_RANK:
        raise ValueError("dimension and rank must be in [1, 65536]")


def check_coordinate(x):
    if not -COORDINATE_LIMIT <= x <= COORDINATE_LIMIT:
        raise ValueError("coordinates must be finite and in [-2**40, 2**40]")
