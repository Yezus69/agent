"""Validated native artifact selection from the build capability manifest."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

TELEMETRY_WIRE_TELEMV1 = "TELEMv1"
TELEMV1_BYTES = 24


def _is_hex(value: object, lengths: tuple[int, ...]) -> bool:
    text = str(value).strip().lower()
    return len(text) in lengths and all(character in "0123456789abcdef" for character in text)


@dataclass(frozen=True, slots=True)
class NativeArtifact:
    tag: str
    path: Path
    sha256: str
    protocol: int
    pixels: bool
    renderer: str
    strict_build: bool
    savestate: bool
    realtime: bool
    rt_protocol: int
    telemetry: str | None = None
    telem_bytes: int = 0
    seed_handshake: bool = False

    def verify(self) -> "NativeArtifact":
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        digest = hashlib.sha256(self.path.read_bytes()).hexdigest()
        if digest != self.sha256:
            raise RuntimeError(
                f"native artifact hash mismatch for {self.path.name}: "
                f"manifest={self.sha256}, actual={digest}"
            )
        if self.protocol != 2:
            raise RuntimeError(f"unsupported bridge protocol {self.protocol}")
        if self.telemetry is None:
            if self.telem_bytes != 0 or self.seed_handshake:
                raise RuntimeError(
                    "native artifact has inconsistent telemetry capabilities"
                )
        elif (
            self.telemetry != TELEMETRY_WIRE_TELEMV1
            or isinstance(self.telem_bytes, bool)
            or not isinstance(self.telem_bytes, int)
            or self.telem_bytes != TELEMV1_BYTES
            or self.seed_handshake is not True
        ):
            raise RuntimeError(
                "native artifact does not expose the required TELEMv1 wire"
            )
        return self


@dataclass(frozen=True, slots=True)
class NativeLauncher:
    """A manifest-attested platform launcher for a native artifact."""

    platform: str
    path: Path
    sha256: str

    def verify(self) -> "NativeLauncher":
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        digest = hashlib.sha256(self.path.read_bytes()).hexdigest()
        if digest != self.sha256:
            raise RuntimeError(
                f"native launcher hash mismatch for {self.path.name}: "
                f"manifest={self.sha256}, actual={digest}"
            )
        return self


class NativeArtifacts:
    def __init__(
        self,
        artifacts: dict[str, NativeArtifact],
        manifest: Path,
        *,
        manifest_sha256: str,
        source_revision: str,
        builder_source_revision: str,
        builder_script_sha256: str,
        launcher: NativeLauncher | None = None,
    ) -> None:
        self.artifacts = dict(artifacts)
        self.manifest = Path(manifest)
        # Preserve the identity of the manifest bytes, not a re-serialized
        # approximation.  A checkpoint can therefore be tied to the exact
        # native build catalogue that produced its experience.
        self.manifest_sha256 = str(manifest_sha256)
        self.source_revision = str(source_revision)
        self.builder_source_revision = str(builder_source_revision)
        self.builder_script_sha256 = str(builder_script_sha256)
        self.launcher = launcher

    @property
    def artifact_sha256s(self) -> dict[str, str]:
        """A stable copy of every artifact digest declared by the build."""

        return {tag: self.artifacts[tag].sha256 for tag in sorted(self.artifacts)}

    @classmethod
    def load(cls, root: str | Path) -> "NativeArtifacts":
        root = Path(root)
        manifest = root / "manifest.json"
        if not manifest.is_file():
            raise FileNotFoundError(
                f"native build manifest is missing: {manifest}; run "
                "scripts/build_sm64_port.ps1 -Mode all (Windows) or "
                "scripts/build_sm64_port.sh --mode all (macOS)"
            )
        raw_manifest = manifest.read_bytes()
        value = json.loads(raw_manifest.decode("utf-8-sig"))
        manifest_version = int(value.get("version", -1))
        if manifest_version not in (2, 3, 4):
            raise ValueError("unsupported native build manifest")
        source_revision = str(value.get("source_revision", "unknown"))
        builder_source_revision = str(
            value.get("builder_source_revision", "unknown")
        )
        builder_script_sha256 = str(value.get("builder_script_sha256", ""))
        if value.get("source_clean") is not True or not _is_hex(
            source_revision, (40, 64)
        ):
            raise ValueError("native manifest does not attest a clean source revision")
        if value.get("builder_source_clean") is not True or not _is_hex(
            builder_source_revision, (40, 64)
        ):
            raise ValueError("native manifest does not attest a clean builder revision")
        if not _is_hex(builder_script_sha256, (64,)):
            raise ValueError("native manifest has no valid builder script digest")
        launcher_value = value.get("launcher")
        launcher: NativeLauncher | None = None
        if launcher_value is not None:
            if not isinstance(launcher_value, dict):
                raise ValueError("native manifest launcher must be an object")
            missing_launcher_fields = {
                "file",
                "platform",
                "sha256",
            } - launcher_value.keys()
            if missing_launcher_fields:
                raise ValueError(
                    "native manifest launcher is missing fields: "
                    f"{sorted(missing_launcher_fields)}"
                )
            launcher_path = (root / str(launcher_value["file"])).resolve()
            if launcher_path.parent != root.resolve():
                raise ValueError("native launcher path escapes binaries directory")
            launcher_platform = str(launcher_value["platform"])
            if launcher_platform != "darwin":
                raise ValueError(
                    f"unsupported native launcher platform {launcher_platform!r}"
                )
            launcher_sha256 = str(launcher_value["sha256"])
            if not _is_hex(launcher_sha256, (64,)):
                raise ValueError("native launcher has no valid SHA-256 digest")
            launcher = NativeLauncher(
                platform=launcher_platform,
                path=launcher_path,
                sha256=launcher_sha256,
            )
        artifacts: dict[str, NativeArtifact] = {}
        for row in value.get("artifacts", []):
            tag = str(row["tag"])
            if tag in artifacts:
                raise ValueError(f"duplicate native artifact tag {tag!r}")
            path = (root / str(row["file"])).resolve()
            if path.parent != root.resolve():
                raise ValueError("native artifact path escapes binaries directory")
            realtime = bool(row["realtime"])
            if manifest_version == 3 and "rt_protocol" not in row:
                raise ValueError(f"artifact {tag!r} has no real-time protocol")
            if manifest_version >= 4:
                required_capabilities = {
                    "rt_protocol",
                    "telemetry",
                    "telem_bytes",
                    "seed_handshake",
                }
                missing_capabilities = sorted(required_capabilities - row.keys())
                if missing_capabilities:
                    raise ValueError(
                        f"artifact {tag!r} is missing capabilities: "
                        f"{missing_capabilities}"
                    )
                telemetry = row["telemetry"]
                telem_bytes = row["telem_bytes"]
                seed_handshake = row["seed_handshake"]
                if telemetry != TELEMETRY_WIRE_TELEMV1:
                    raise ValueError(
                        f"artifact {tag!r} has unsupported telemetry "
                        f"{telemetry!r}"
                    )
                if (
                    isinstance(telem_bytes, bool)
                    or not isinstance(telem_bytes, int)
                    or telem_bytes != TELEMV1_BYTES
                ):
                    raise ValueError(
                        f"artifact {tag!r} must declare "
                        f"telem_bytes={TELEMV1_BYTES}"
                    )
                if seed_handshake is not True:
                    raise ValueError(
                        f"artifact {tag!r} must require the seed handshake"
                    )
            else:
                telemetry = None
                telem_bytes = 0
                seed_handshake = False
            artifacts[tag] = NativeArtifact(
                tag=tag,
                path=path,
                sha256=str(row["sha256"]),
                protocol=int(row["protocol"]),
                pixels=bool(row["pixels"]),
                renderer=str(row["renderer"]),
                strict_build=bool(row["strict_build"]),
                savestate=bool(row["savestate"]),
                realtime=realtime,
                # Version 2 manifests predate the exact-action FIFO contract.
                rt_protocol=int(row.get("rt_protocol", 1 if realtime else 0)),
                telemetry=telemetry,
                telem_bytes=telem_bytes,
                seed_handshake=seed_handshake,
            )
        if not artifacts:
            raise ValueError("native build manifest contains no artifacts")
        return cls(
            artifacts,
            manifest,
            manifest_sha256=hashlib.sha256(raw_manifest).hexdigest(),
            source_revision=source_revision,
            builder_source_revision=builder_source_revision,
            builder_script_sha256=builder_script_sha256,
            launcher=launcher,
        )

    def require_launcher(self, platform: str) -> NativeLauncher:
        """Return the verified launcher required by ``platform``."""

        if not isinstance(platform, str) or not platform:
            raise ValueError("native launcher platform must be explicit")
        if self.launcher is None:
            raise RuntimeError(
                f"native manifest has no launcher for platform {platform!r}"
            )
        if self.launcher.platform != platform:
            raise RuntimeError(
                f"native launcher targets {self.launcher.platform!r}, "
                f"required {platform!r}"
            )
        return self.launcher.verify()

    def require(
        self,
        tag: str,
        *,
        pixels: bool | None = None,
        strict: bool | None = None,
        savestate: bool | None = None,
        realtime: bool | None = None,
        rt_protocol: int | None = None,
        telemetry: str | None = None,
        telem_bytes: int | None = None,
        seed_handshake: bool | None = None,
    ) -> NativeArtifact:
        try:
            artifact = self.artifacts[tag]
        except KeyError as exc:
            raise KeyError(
                f"native artifact {tag!r} is absent from {self.manifest}"
            ) from exc
        expected = {
            "pixels": pixels,
            "strict_build": strict,
            "savestate": savestate,
            "realtime": realtime,
        }
        for field, wanted in expected.items():
            if wanted is not None and bool(getattr(artifact, field)) != wanted:
                raise RuntimeError(
                    f"artifact {tag!r} has {field}={getattr(artifact, field)}, "
                    f"required {wanted}"
                )
        if rt_protocol is not None and artifact.rt_protocol != rt_protocol:
            raise RuntimeError(
                f"artifact {tag!r} has rt_protocol={artifact.rt_protocol}, "
                f"required {rt_protocol}"
            )
        if telemetry is not None and artifact.telemetry != telemetry:
            raise RuntimeError(
                f"artifact {tag!r} has telemetry={artifact.telemetry!r}, "
                f"required {telemetry!r}"
            )
        if telem_bytes is not None and artifact.telem_bytes != telem_bytes:
            raise RuntimeError(
                f"artifact {tag!r} has telem_bytes={artifact.telem_bytes}, "
                f"required {telem_bytes}"
            )
        if (
            seed_handshake is not None
            and artifact.seed_handshake is not seed_handshake
        ):
            raise RuntimeError(
                f"artifact {tag!r} has "
                f"seed_handshake={artifact.seed_handshake}, "
                f"required {seed_handshake}"
            )
        return artifact.verify()


__all__ = [
    "NativeArtifact",
    "NativeArtifacts",
    "NativeLauncher",
    "TELEMETRY_WIRE_TELEMV1",
    "TELEMV1_BYTES",
]
