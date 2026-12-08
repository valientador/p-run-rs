import { execFile } from "node:child_process";
import { createHash } from "node:crypto";
import { createReadStream } from "node:fs";
import { mkdir, rename, rm, stat, writeFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";
import { PROFILES } from "../web/profiles.mjs";

const curl = promisify(execFile);
const assets = new URL("../web/assets/", import.meta.url);
const offline = process.argv.includes("--offline");

async function matchesProfile(file, profile) {
    try {
        if ((await stat(file)).size !== profile.bytes) return false;
        const hash = createHash("sha256");
        for await (const chunk of createReadStream(file)) hash.update(chunk);
        return hash.digest("hex") === profile.sha256;
    } catch (error) {
        if (error.code === "ENOENT") return false;
        throw error;
    }
}

await mkdir(assets, { recursive: true });
const catalogue = [];
for (const { id, arch, name, file, bytes, sha256, w4a8, url } of Object.values(PROFILES)) {
    const profile = { id, arch, name, file, bytes, sha256, w4a8, url };
    const destination = new URL(file, assets);
    if (!(await matchesProfile(destination, profile))) {
        if (offline) throw new Error(`Missing or invalid local fixture: ${file}`);
        const partial = new URL(`${file}.${process.pid}.part`, assets);
        try {
            await curl("curl", [
                "--fail", "--silent", "--show-error", "--location", "--retry", "3", "--retry-all-errors",
                "--connect-timeout", "20", "--max-time", "180", "--output", fileURLToPath(partial), url,
            ]);
            if (!(await matchesProfile(partial, profile))) {
                throw new Error(`Downloaded size or SHA-256 mismatch: ${file}`);
            }
            await rename(partial, destination);
        } finally {
            await rm(partial, { force: true });
        }
    }
    console.log(`Verified ${file} (${bytes} bytes)`);
    catalogue.push(profile);
}
await writeFile(new URL("models.json", assets), JSON.stringify(catalogue, null, 2) + "\n");
