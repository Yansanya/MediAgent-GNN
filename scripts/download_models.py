#!/usr/bin/env python3
"""下载本地部署用的开源模型权重，并记录来源与校验和。

用法:
    uv run python -I scripts/download_models.py [--models-dir models] [--force] [--verify-only]

说明:
    - 优先使用国内镜像源（ModelScope）；每个文件按 urls 的顺序依次尝试，全部失败才报错。
    - 每个模型放在 models/<模型名>/ 下的独立目录里，文件并行下载；中断后重跑会从断点续传。
    - size / sha256 / git_blob_sha1 中填了的都会被校验；已存在且校验通过的文件会被跳过。
    - 只收 safetensors 格式的权重：.bin / .pt 在加载时会执行文件里的 pickle 代码。
    - 来源、版本与 sha256 写入 models/manifest.json。

模型:
    Qwen3.5-9B  通义千问 Qwen3.5-9B（Apache-2.0）：语言模型 9B，另带视觉编码器；本项目只用语言模型
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import errno
import hashlib
import http.client
import json
import re
import socket
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) mediagent-gnn-model-downloader"
RETRIES = 8
TIMEOUT = 60  # 单次网络读操作的超时秒数
CHUNK = 4 << 20
WORKERS = 4  # 同时下载的文件数：实测单连接约 8 MB/s，并行几个合计约 12 MB/s
PROGRESS_EVERY = 15.0  # 每下载这么多秒打印一次进度
PRINT_LOCK = threading.Lock()

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 同一仓库在两个平台上内容一致（逐个文件核对过，见下方校验表的说明），但各有各的提交号。
# hf-mirror.com 是 HuggingFace 的国内镜像，偶尔返回 429（请求过多）；huggingface.co 本机直连不通，留作最后的备用。
MODELSCOPE_BASE = (
    "https://www.modelscope.cn/api/v1/models/{repo}/repo?Revision={revision}&FilePath={path}"
)
HF_ENDPOINTS = ("https://hf-mirror.com", "https://huggingface.co")

# ---- 通义千问 Qwen3.5-9B ----
# 模型页面: https://www.modelscope.cn/models/Qwen/Qwen3.5-9B
QWEN_NAME = "Qwen3.5-9B"
QWEN_REPO = "Qwen/Qwen3.5-9B"
QWEN_MODELSCOPE_REVISION = "460979c3d11864dd16408d860ac930a360a2fac2"  # master，2026-07-18
QWEN_HF_REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"  # main，2026-03-02

# 路径、字节数、sha256、git blob 哈希（记录于 2026-11-27）。
# sha256 取自 ModelScope 的 LFS 元数据：权重与 tokenizer.json 另与 HuggingFace 的 LFS 元数据核对一致；
# 其余小文件在 HuggingFace 上不经 LFS 存储，用它的 git blob 哈希独立校验。
# .gitattributes 对本地部署没有用，不下载。
QWEN_FILES = (
    ("LICENSE", 11343, "50cbab8a892c5f2993b8c7351a99182507472def3b1374558308605d99b86b32", None),
    (
        "README.md",
        77643,
        "c5f5a8c2dddab69cfbf05279235aa5fddb137939a06539c4c7637aa900fef6d0",
        "0f3972cb2c995a86bde9ac92440da530fe2b2c68",
    ),
    (
        "chat_template.jinja",
        7756,
        "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715",
        "a585dec894e63da457d9440ec6aa7caa16d20860",
    ),
    (
        "config.json",
        3126,
        "d0883072e01861ed0b2d47be3c16c36a8e81c224c7ffaa310c6558fb3f932b05",
        "273ce437e01baf96a07cd9eb3d5f48bac8d7c657",
    ),
    (
        "configuration.json",
        51,
        "2d4464e2ead06bc9bc718c781309ad1e7baded626d66e8dcdc8b469ba185faf0",
        None,
    ),
    (
        "merges.txt",
        3353259,
        "a9d356d7bdf1ef4949e3e748e95b8e10ad9d4e2e838eddc38a0a7b6b94d1db8d",
        "a494e019ca1502219fd0128658b979e5f05ae8e8",
    ),
    (
        "model.safetensors-00001-of-00004.safetensors",
        5276436216,
        "db6f444b43d318c92f360a13a25561a6a65b10c0631b8ed305a426dbaa6c380e",
        None,
    ),
    (
        "model.safetensors-00002-of-00004.safetensors",
        5335161512,
        "31c7d7e2dd5d207840b31cc59083c8f4c4718959149e0358c0364052bb9a0330",
        None,
    ),
    (
        "model.safetensors-00003-of-00004.safetensors",
        5368717440,
        "7ec36ba3a4176a44c3c0876ad80c56a2f70c84bf008d82e9501df642f17dadec",
        None,
    ),
    (
        "model.safetensors-00004-of-00004.safetensors",
        3325995712,
        "b62b0c4cd7e44edee103ee8f4fe225f246d5e768e07bfd5f25b63a8aa1fdd0c6",
        None,
    ),
    (
        "model.safetensors.index.json",
        79657,
        "26d3539b516be613f39563617cb9d33b3f83d401298125be392c80cefb8f7fe5",
        "e4c1cb7dba5096b43b9d92bc781aba5e3aa8acd8",
    ),
    (
        "preprocessor_config.json",
        390,
        "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516",
        "2ea84a437d448ff71b08df68fdd949d5cc4ebb64",
    ),
    (
        "tokenizer.json",
        12807982,
        "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
        None,
    ),
    (
        "tokenizer_config.json",
        16710,
        "316230d6a809701f4db5ea8f8fc862bc3a6f3229c937c174e674ff3ca0a64ac8",
        "eda48d3e75a8e59a8479ee4ec8b37f76e711d9c1",
    ),
    (
        "video_preprocessor_config.json",
        385,
        "7768af27c1fafa9cc9011c1dc20067e03f8915e03b63504550e11d5066986d13",
        "3ba673a5ad7d4d13f54155ecd38b2a94a6dac8fe",
    ),
    (
        "vocab.json",
        6722759,
        "ce99b4cb2983d118806ce0a8b777a35b093e2000a503ebde25853284c9dfa003",
        "0aa0ce0658d60ac4a5d609f4eadb0e8e43514176",
    ),
)
# ModelScope 转存时改写过这两个文件，与 HuggingFace 上的内容不同（LICENSE 大小都不一样），只从 ModelScope 下载。
QWEN_MODELSCOPE_ONLY = {"LICENSE", "configuration.json"}


@dataclasses.dataclass(frozen=True)
class RemoteFile:
    """一个待下载的远程文件。"""

    model: str
    path: str
    urls: tuple[str, ...]
    size: int
    sha256: str
    git_blob_sha1: str | None = None


@dataclasses.dataclass(frozen=True)
class ModelWeights:
    """一个开源模型权重仓库：固定到具体提交，逐个文件记录大小与校验和。"""

    name: str
    repo: str
    modelscope_revision: str
    hf_revision: str
    license: str
    note: str
    files: tuple[RemoteFile, ...]


def urls_for(path: str, *, hf: bool = True) -> tuple[str, ...]:
    """一个文件的候选地址：先 ModelScope（国内），再 HuggingFace 的镜像与官方站。"""
    quoted = urllib.parse.quote(path)
    urls = [MODELSCOPE_BASE.format(repo=QWEN_REPO, revision=QWEN_MODELSCOPE_REVISION, path=quoted)]
    if hf:
        urls += [
            f"{endpoint}/{QWEN_REPO}/resolve/{QWEN_HF_REVISION}/{quoted}"
            for endpoint in HF_ENDPOINTS
        ]
    return tuple(urls)


def build_models() -> list[ModelWeights]:
    files = tuple(
        RemoteFile(
            model=QWEN_NAME,
            path=path,
            urls=urls_for(path, hf=path not in QWEN_MODELSCOPE_ONLY),
            size=size,
            sha256=sha256,
            git_blob_sha1=git_blob_sha1,
        )
        for path, size, sha256, git_blob_sha1 in QWEN_FILES
    )
    return [
        ModelWeights(
            name=QWEN_NAME,
            repo=QWEN_REPO,
            modelscope_revision=QWEN_MODELSCOPE_REVISION,
            hf_revision=QWEN_HF_REVISION,
            license="apache-2.0",
            note="通义千问 Qwen3.5-9B：语言模型 9B，另带视觉编码器；本项目只用语言模型",
            files=files,
        )
    ]


class DownloadError(Exception):
    pass


def say(message: str) -> None:
    """多个文件并行下载时，一行进度不被别的线程打断。"""
    with PRINT_LOCK:
        print(message, flush=True)


def digest_file(path: Path, algo: str) -> str:
    h = hashlib.new(algo)
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def git_blob_sha1(path: Path) -> str:
    """git 对象库中该文件对应的 blob 哈希，用于与 HuggingFace 的文件列表比对。"""
    h = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect(path: Path, spec: RemoteFile) -> tuple[str, list[str]]:
    """返回文件的 sha256 与校验未通过的原因；空列表表示通过。"""
    problems = []
    size = path.stat().st_size
    if size != spec.size:
        problems.append(f"大小不符：期望 {spec.size}，实际 {size}")
    sha256 = digest_file(path, "sha256")
    if sha256 != spec.sha256:
        problems.append(f"sha256 不符：期望 {spec.sha256}，实际 {sha256}")
    if spec.git_blob_sha1 is not None:
        actual = git_blob_sha1(path)
        if actual != spec.git_blob_sha1:
            problems.append(f"git blob 哈希不符：期望 {spec.git_blob_sha1}，实际 {actual}")
    return sha256, problems


def download(url: str, dest: Path, spec: RemoteFile) -> tuple[float, int, str]:
    """流式下载到 .part 文件，边下边算 sha256，校验通过后改名；返回 (耗时秒, 续传的字节数, sha256)。

    .part 是上次中断留下的半截文件：已有的部分读一遍算进哈希，其余的用 HTTP Range 接着下。
    """
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    if have > spec.size:  # 比完整文件还大，只可能是坏了
        have = 0
    digest = hashlib.sha256()
    if have:
        with part.open("rb") as f:
            for chunk in iter(lambda: f.read(CHUNK), b""):
                digest.update(chunk)

    started = time.monotonic()
    received = have
    if have < spec.size:
        headers = {"User-Agent": USER_AGENT}
        if have:
            headers["Range"] = f"bytes={have}-"
        request = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
            # 是否按请求续传以 Content-Range 为准，不看状态码：ModelScope 的小文件接口返回 200，
            # 但 Content-Range 和正文都只有从请求处开始的后半截（权重分片走 CDN，返回的是标准的 206）。
            range_header = re.fullmatch(
                r"bytes (\d+)-(\d+)/(\d+)", response.getheader("Content-Range") or ""
            )
            resumed = bool(have) and range_header is not None and int(range_header[1]) == have
            if not resumed:  # 服务端没有按请求续传：已有的部分作废，从头重下
                have, digest = 0, hashlib.sha256()
                received = 0
            last_report = time.monotonic()
            with part.open("ab" if resumed else "wb") as out:
                while chunk := response.read(CHUNK):
                    out.write(chunk)
                    digest.update(chunk)
                    received += len(chunk)
                    now = time.monotonic()
                    if now - last_report >= PROGRESS_EVERY:
                        speed = (received - have) / 1e6 / (now - started)
                        say(
                            f"[进度] {spec.model}/{spec.path}  {received / 1e9:.2f}/{spec.size / 1e9:.2f} GB"
                            f"（{100 * received / spec.size:.0f}%）  {speed:.1f} MB/s"
                        )
                        last_report = now

    sha256 = digest.hexdigest()
    problems = []
    if received != spec.size:
        problems.append(f"大小不符：期望 {spec.size}，实际 {received}")
    if sha256 != spec.sha256:
        problems.append(f"sha256 不符：期望 {spec.sha256}，实际 {sha256}")
    if problems:
        raise DownloadError("；".join(problems))
    part.replace(dest)
    return time.monotonic() - started, have, sha256


def ensure_file(
    spec: RemoteFile, models_dir: Path, previous: dict[str, dict], *, force: bool, verify_only: bool
) -> dict:
    dest = models_dir / spec.model / spec.path
    part = dest.with_name(dest.name + ".part")
    key = f"{spec.model}/{spec.path}"
    record = {"model": spec.model, "path": spec.path, "urls": list(spec.urls)}

    if dest.exists():
        sha256, problems = inspect(dest, spec)
        if not problems and not force:
            say(f"[跳过] {key}（已存在且校验通过）")
            record.update(
                bytes=dest.stat().st_size,
                sha256=sha256,
                # 来源沿用旧清单里的记录；旧清单里没有（比如上次运行中途失败、没写清单）就如实写明
                downloaded_from=previous.get(key, {}).get("downloaded_from")
                or "已有文件，本次只校验",
            )
            return record
        if verify_only:
            say(f"[失败] {key}：{'；'.join(problems) or '需要重新下载'}")
            raise DownloadError(key)
        dest.unlink()
    elif verify_only:
        say(f"[缺失] {key}")
        raise DownloadError(key)

    failures = []
    dest.parent.mkdir(parents=True, exist_ok=True)
    for url in spec.urls:
        for attempt in range(1, RETRIES + 1):
            attempt_started = time.monotonic()
            say(f"[下载] {key}  第 {attempt} 次  <- {url[:110]}")
            try:
                elapsed, resumed, sha256 = download(url, dest, spec)
            except urllib.error.HTTPError as exc:
                spent = time.monotonic() - attempt_started
                failures.append(f"{url} -> HTTP {exc.code} {exc.reason}（{spent:.1f}s）")
                say(f"    失败（{spent:.1f}s）：HTTP {exc.code} {exc.reason}")
                if 400 <= exc.code < 500 and exc.code != 429:  # 地址本身不对，重试没有用
                    break
            except urllib.error.URLError as exc:
                spent = time.monotonic() - attempt_started
                failures.append(f"{url} -> {type(exc).__name__}: {exc}（{spent:.1f}s）")
                say(f"    失败（{spent:.1f}s）：{type(exc).__name__}: {str(exc)[:200]}")
                unreachable = isinstance(exc.reason, socket.gaierror) or (
                    isinstance(exc.reason, OSError)
                    and exc.reason.errno in (errno.ENETUNREACH, errno.EHOSTUNREACH)
                )
                if unreachable:  # 网络不可达、域名解析失败：这台机器到不了这个地址，再试也是白等
                    break
            except (
                http.client.HTTPException,
                TimeoutError,
                ConnectionError,
            ) as exc:  # 传输中断：同一地址重试，已下载的部分保留，接着下
                spent = time.monotonic() - attempt_started
                failures.append(f"{url} -> {type(exc).__name__}: {exc}（{spent:.1f}s）")
                say(f"    失败（{spent:.1f}s）：{type(exc).__name__}: {str(exc)[:200]}")
            except DownloadError as exc:  # 校验不过：半截文件作废，换下一个地址
                failures.append(f"{url} -> 校验失败：{exc}")
                say(f"    校验失败：{exc}")
                part.unlink(missing_ok=True)
                break
            else:
                size = dest.stat().st_size
                tail = f"（其中续传 {resumed / 1e9:.2f} GB）" if resumed else ""
                say(f"[完成] {key}  {size / 1e9:.2f} GB，{elapsed:.1f}s{tail}")
                record.update(bytes=size, sha256=sha256, downloaded_from=url)
                return record
            time.sleep(min(attempt, 5))  # 多半是限流或网络抖动，等一等再续传

    raise DownloadError(f"{key} 的所有下载地址均失败：\n  " + "\n  ".join(failures))


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=PROJECT_ROOT / "models",
        help="权重目录（默认：项目下的 models/）",
    )
    parser.add_argument("--force", action="store_true", help="即使已存在也重新下载")
    parser.add_argument("--verify-only", action="store_true", help="只校验已有文件，不下载")
    args = parser.parse_args()

    models_dir = args.models_dir
    manifest_path = models_dir / "manifest.json"
    old_manifest = {}
    if manifest_path.exists():
        old_manifest = json.loads(manifest_path.read_text("utf-8"))
    previous = {f"{f['model']}/{f['path']}": f for f in old_manifest.get("files", [])}

    started = time.monotonic()
    records, failures = [], []
    models = build_models()
    for weights in models:
        if not args.verify_only:
            (models_dir / weights.name).mkdir(parents=True, exist_ok=True)
        # 大文件先下、小文件收尾，免得最后只剩一个文件在跑
        specs = sorted(weights.files, key=lambda spec: -spec.size)
        with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
            futures = [
                pool.submit(
                    ensure_file,
                    spec,
                    models_dir,
                    previous,
                    force=args.force,
                    verify_only=args.verify_only,
                )
                for spec in specs
            ]
            for future in futures:
                try:
                    records.append(future.result())
                except DownloadError as exc:
                    failures.append(str(exc))

    if failures:
        print("\n以下文件处理失败：\n  " + "\n  ".join(failures), file=sys.stderr)
        return 1
    total = sum(record["bytes"] for record in records)
    summary = (
        f"\n共 {len(records)} 个文件、{total / 1e9:.2f} GB，用时 {time.monotonic() - started:.1f}s"
    )
    if args.verify_only:
        say(summary + "，全部校验通过")
        return 0

    content = {
        "models": {
            weights.name: {
                "source": f"ModelScope {weights.repo}",
                "revision": weights.modelscope_revision,
                "hf_revision": weights.hf_revision,
                "license": weights.license,
                "note": weights.note,
            }
            for weights in models
        },
        "files": sorted(records, key=lambda r: (r["model"], r["path"])),
    }
    # 内容没变时沿用原来的时间戳，免得每次运行都让清单产生改动
    unchanged = all(old_manifest.get(key) == value for key, value in content.items())
    manifest = {
        "generated_at": (
            old_manifest.get("generated_at")
            if unchanged
            else datetime.now(UTC).isoformat(timespec="seconds")
        ),
        **content,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", "utf-8")
    say(summary + f"，清单已写入 {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
