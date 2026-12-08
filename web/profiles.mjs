export const MODEL_REPO = "314rock/supertonic-3-prk";
export const MODEL_REVISION = "01b3645b77d22abbe96d25c3e6b66697326eca56";
export const DEFAULT_MODEL_BASE_URL = `https://huggingface.co/${MODEL_REPO}/resolve/${MODEL_REVISION}/`;

export const HOLOS_MODEL_REPO = "314rock/holostts-prk";
export const HOLOS_MODEL_REVISION = "3b553a1d6e5661bd0ff96d9569c246a19f427d87";
export const DEFAULT_HOLOS_MODEL_BASE_URL = `https://huggingface.co/${HOLOS_MODEL_REPO}/resolve/${HOLOS_MODEL_REVISION}/`;

function defineProfile(id, arch, name, file, bytes, sha256, w4a8, baseUrl) {
    const url = `${baseUrl}${file}`;
    const cacheKey = `${url}?v=${sha256}`;
    return Object.freeze({ id, arch, name, file, bytes, sha256, w4a8, url, cacheKey });
}

export const PROFILES = Object.freeze({
    small: defineProfile(
        "small",
        "supertonic-3",
        "Supertonic 3 Small",
        "supertonic-3-small.prk",
        74_139_520,
        "9930f1d2c7b080baa5271fbda285995fb7366b2cf7768f8bbb285cbdcb4e42ee",
        true,
        DEFAULT_MODEL_BASE_URL,
    ),
    compact: defineProfile(
        "compact",
        "supertonic-3",
        "Supertonic 3 Compact",
        "supertonic-3-compact.prk",
        81_901_696,
        "e2df8ba64eda4785d1c5e952183424fea23a1f95cc08f61207107f681a576c69",
        true,
        DEFAULT_MODEL_BASE_URL,
    ),
    balanced: defineProfile(
        "balanced",
        "supertonic-3",
        "Supertonic 3 Balanced",
        "supertonic-3-balanced.prk",
        104_579_200,
        "913bc85ed788993e949b45a0065369c527726c9fa8f93cc80d28543be90b0f93",
        true,
        DEFAULT_MODEL_BASE_URL,
    ),
    int8: defineProfile(
        "int8",
        "supertonic-3",
        "Supertonic 3 INT8",
        "supertonic-3-int8.prk",
        133_939_328,
        "8307b76041f06b692739fb8169f408e4cedba19a493dd2d06952d7cecad39ccc",
        false,
        DEFAULT_MODEL_BASE_URL,
    ),
    fp32: defineProfile(
        "fp32",
        "supertonic-3",
        "Supertonic 3 FP32",
        "supertonic-3-fp32.prk",
        397_594_624,
        "b4b29bcd4c574177e1e07167adc5ea9d4e5e8ae2064b73fef8677ea22be1ab6b",
        false,
        DEFAULT_MODEL_BASE_URL,
    ),
    "holos-quality": defineProfile(
        "holos-quality",
        "holos-v1",
        "HolosTTS Quality",
        "holostts-quality.prk",
        150_974_272,
        "df7d4c269c3eaf63ce8d5d83851c032fdabd4cdb9d3ae4851e964bb89adcf7e0",
        true,
        DEFAULT_HOLOS_MODEL_BASE_URL,
    ),
    "holos-balanced": defineProfile(
        "holos-balanced",
        "holos-v1",
        "HolosTTS Balanced",
        "holostts-balanced.prk",
        127_010_624,
        "f4079f2c60c0b283b3559396be493b6f18f7b7d0d64d0355b8a5321686777b51",
        true,
        DEFAULT_HOLOS_MODEL_BASE_URL,
    ),
    "holos-compact": defineProfile(
        "holos-compact",
        "holos-v1",
        "HolosTTS Compact",
        "holostts-compact.prk",
        121_849_664,
        "8ca9bf4adb7b2202b65b328d937eab45b26f4ca899f4acb6ae21f49fc60d772f",
        true,
        DEFAULT_HOLOS_MODEL_BASE_URL,
    ),
    "holos-small": defineProfile(
        "holos-small",
        "holos-v1",
        "HolosTTS Small",
        "holostts-small.prk",
        116_992_320,
        "6c7309bfe1c78719b9873c748ab5f4722240f84137af985792be8709f2d4d2ba",
        true,
        DEFAULT_HOLOS_MODEL_BASE_URL,
    ),
    "holos-mini": defineProfile(
        "holos-mini",
        "holos-v1",
        "HolosTTS Mini",
        "holostts-mini.prk",
        110_734_656,
        "a0376c21c1f711e2749ecd2cc97721b650cc3cf3d70f95f13c07bb26ee87132e",
        true,
        DEFAULT_HOLOS_MODEL_BASE_URL,
    ),
    "holos-nano": defineProfile(
        "holos-nano",
        "holos-v1",
        "HolosTTS Nano",
        "holostts-nano.prk",
        98_151_744,
        "ae74a44c80a23f3ccb6e63259daa3b9edfab147f8cbfa3d14d82ccd032fa3b01",
        true,
        DEFAULT_HOLOS_MODEL_BASE_URL,
    ),
});

export function resolveProfile(profileId, { baseUrl } = {}) {
    if (typeof profileId !== "string" || !Object.hasOwn(PROFILES, profileId)) {
        const valid = Object.keys(PROFILES).join(", ");
        throw new TypeError(`Unknown P-Run model profile "${String(profileId)}". Choose one of: ${valid}.`);
    }
    const profile = PROFILES[profileId];
    if (!baseUrl) return profile;
    const base = new URL(baseUrl, globalThis.location?.href ?? import.meta.url);
    if (!base.pathname.endsWith("/")) base.pathname += "/";
    const url = new URL(profile.file, base).href;
    return Object.freeze({ ...profile, url });
}
