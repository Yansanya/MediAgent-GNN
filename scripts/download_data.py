#!/usr/bin/env python3
"""下载项目所需的原始数据集，并记录来源与校验和。

用法:
    uv run python -I scripts/download_data.py [--data-dir data] [--force] [--verify-only]

说明:
    - 优先使用国内镜像源；每个文件按 urls 的顺序依次尝试，全部失败才报错。
    - 每个数据集放在 data/raw/<数据集名>/ 下的独立目录里，压缩包解压到各自的子目录。
    - size / sha256 / git_blob_sha1 中填了的都会被校验；已存在且校验通过的文件会被跳过。
    - 来源、版本与 sha256 写入 data/manifest.json。

数据集:
    openkg_diseasekg  OpenKG「DiseaseKG：基于 cnSchema 常见疾病信息知识图谱」
    medqa             MedQA 官方数据包 data_clean.zip（题目 + 教科书）
    medqa_bigbio      bigbio/med_qa 镜像的少量文件，仅用于与官方数据交叉校验
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import http.client
import json
import shutil
import sys
import time
import urllib.error
import urllib.request
import zipfile
from datetime import UTC, datetime
from pathlib import Path

USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) mediagent-gnn-data-downloader"
RETRIES = 3
TIMEOUT = 60  # 单次网络读操作的超时秒数
CHUNK = 1 << 20
PROGRESS_EVERY = 32 << 20  # 每下载这么多字节打印一次进度

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ---- OpenKG「DiseaseKG：基于 cnSchema 常见疾病信息知识图谱」----
# 数据集页面: http://openkg.cn/dataset/disease-information
# 资源 ID 对应页面上的下载链接；站点在国内（阿里云北京节点）。
OPENKG_PAGE = "http://openkg.cn/dataset/disease-information"
OPENKG_BASE = "http://data.openkg.cn/dataset/36a6d258-554c-4404-92de-136aa59fa2aa/resource"

# 同一份 medical.json 的 GitHub 副本：先走国内加速前缀，最后才是直连。
# 内容可用 GitHub API 给出的 git blob 哈希独立校验（不依赖下载渠道）。
GITHUB_RAW = (
    "https://raw.githubusercontent.com/liuhuanyong/QASystemOnMedicalKG/"
    "643eccb0dc53635cc14a9a9f3cdb39372a80af62/data/medical.json"
)
GITHUB_PROXIES = (
    "https://gh-proxy.com/",
    "https://ghfast.top/",
    "https://ghproxy.net/",
)

# ---- MedQA 官方数据包 data_clean.zip ----
# 官方发布在 Google Drive（本机不可达）；ModelScope 镜像与之同名，且平台给出了 sha256。
# SHA256 取自 ModelScope 的 LFS 元数据（X-Linked-ETag）。
MODELSCOPE_REPO = "AI-ModelScope/med_qa"
MODELSCOPE_BASE = f"https://www.modelscope.cn/api/v1/datasets/{MODELSCOPE_REPO}/repo"
MEDQA_REVISION = "ef980c77de75db02c2d75c580d7779e2b571deba"
BIGBIO_INFOS_REVISION = "9099af5d9db55ffe8354e11234658571b426056a"

# ---- bigbio/med_qa 的 parquet（仅用于与官方数据交叉校验）----
# 先走 hf-mirror.com，再试 huggingface.co；sha256 取自 HF 的 LFS 元数据。
HF_ENDPOINTS = ("https://hf-mirror.com", "https://huggingface.co")
BIGBIO_REPO = "bigbio/med_qa"
BIGBIO_REVISION = "484a6c066fe8e75c83edea0c88b5169316714fcd"
BIGBIO_PARQUET = (
    (
        "med_qa_zh_4options_source/test-00000-of-00001.parquet",
        597376,
        "ac9ddd6cf0e45f4ab224f4b1014c5945fbdb1ca67ad6a057ce5b0e4929c7a55c",
    ),
    (
        "med_qa_zh_4options_source/validation-00000-of-00001.parquet",
        599082,
        "f296a49bbd6099259a8405081c8cb982ed91741f920dd6b2cbf69c517b76b6d3",
    ),
    (
        "med_qa_zh_4options_source/train-00000-of-00001.parquet",
        4702882,
        "b0c5a5d21845cefcb63cafaa7e326e537d77040129405ba845ed7d85cdcaca51",
    ),
    (
        "med_qa_en_4options_source/test-00000-of-00001.parquet",
        1005239,
        "b50b49fad2642c10ed343c6174d5ab0cb8efad434e7b66465ac471094eb57deb",
    ),
    (
        "med_qa_en_4options_source/validation-00000-of-00001.parquet",
        972283,
        "6962f5537d8a349244208f02583ee9bc5ef2807e4aee912c33dfbd240feb5620",
    ),
    (
        "med_qa_en_4options_source/train-00000-of-00001.parquet",
        7676012,
        "b8355af7b58b9de2bf95751b1f7c3ae30be4b4df0c2f7ae0998c0866a7fd5e2b",
    ),
)


@dataclasses.dataclass(frozen=True)
class RemoteFile:
    """一个待下载的远程文件。"""

    dataset: str
    path: str
    urls: tuple[str, ...]
    size: int | None = None
    sha256: str | None = None
    git_blob_sha1: str | None = None
    note: str = ""


def build_files() -> list[RemoteFile]:
    # OpenKG 没有公布校验和，相关 sha256 是首次下载（2026-11-25）时记录的值：medical.json 另经
    # GitHub 副本的 git blob 哈希验证；entities.json 与 relations.json 可由 medical.json 精确重建
    # （见 scripts/analyze_kg.py 的"文件间对账"），三者互相印证。
    files = [
        RemoteFile(
            "openkg_diseasekg",
            "medical.json",
            urls=(
                f"{OPENKG_BASE}/4c2d53c3-7a01-43ff-82b3-08fcf4442b11/download/medical.json",
                *(proxy + GITHUB_RAW for proxy in GITHUB_PROXIES),
                GITHUB_RAW,
            ),
            size=47138917,
            sha256="268f8e824df0ca49e6dcd98c95babf1db04fef0b89b9483854bb637586d1e49d",
            git_blob_sha1="cf2f029f48719d621db377ca126e3542bb89d89a",
            note="以疾病为核心的结构化数据：疾病、症状、药物、检查、食物、科室等",
        ),
        RemoteFile(
            "openkg_diseasekg",
            "entities.json",
            urls=(f"{OPENKG_BASE}/9c42691f-9d3d-499a-b78e-87fde44aab12/download/entities.json",),
            size=34477127,
            sha256="e07029bd3db3202d134a71f8693201f4662c78fa5fa61ba07267851db64cf297",
            note="从 medical.json 整理出的实体文件",
        ),
        RemoteFile(
            "openkg_diseasekg",
            "relations.json",
            urls=(f"{OPENKG_BASE}/9993255c-f8e8-4b2f-ad89-b8efcada202c/download/relations.json",),
            size=44136250,
            sha256="d1c5a1d4589050c053b13980ded194f4ba7ef59fca7e1841da93279b802f34b3",
            note="从 medical.json 整理出的关系文件",
        ),
        RemoteFile(
            "openkg_diseasekg",
            "diseasekgcnschmaknowledge-graph.pdf",
            urls=(
                f"{OPENKG_BASE}/ae9a7495-370b-41a6-a804-25a1b1e3cf1d/download/diseasekgcnschmaknowledge-graph.pdf",
            ),
            size=453650,
            sha256="15d26d826585f569d75200b3937694e627210bee56b1dc99d7a60bbba26bc8bb",
            note="官方帮助文档：数据获取与处理、图谱搭建",
        ),
        RemoteFile(
            "medqa",
            "data_clean.zip",
            urls=(f"{MODELSCOPE_BASE}?Revision={MEDQA_REVISION}&FilePath=data_clean.zip",),
            size=131741885,
            sha256="1c2ca8130b3d86d9a99a432ab9bef14f3bb9807bef20facd9ac86ba36960f629",
            note="MedQA 官方数据包：题目（US / Mainland / Taiwan）与教科书",
        ),
        RemoteFile(
            "medqa_bigbio",
            "dataset_infos.json",
            urls=(
                f"{MODELSCOPE_BASE}?Revision={BIGBIO_INFOS_REVISION}&FilePath=dataset_infos.json",
            ),
            size=6016,
            sha256="4f79fc505cbfc8fb16133af8b8e4397ad170561ed2da26ecd5b45ed9876766d9",
            note="bigbio 版 MedQA 的划分统计，用于与官方数据对账",
        ),
    ]
    for path, size, sha256 in BIGBIO_PARQUET:
        files.append(
            RemoteFile(
                "medqa_bigbio",
                path,
                urls=tuple(
                    f"{endpoint}/datasets/{BIGBIO_REPO}/resolve/{BIGBIO_REVISION}/{path}"
                    for endpoint in HF_ENDPOINTS
                ),
                size=size,
                sha256=sha256,
                note="bigbio 版 MedQA，用于与官方数据逐条交叉校验",
            )
        )
    return files


class DownloadError(Exception):
    pass


def digest_file(path: Path, algo: str) -> str:
    h = hashlib.new(algo)
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def git_blob_sha1(path: Path) -> str:
    """git 对象库中该文件对应的 blob 哈希，用于与 GitHub API 返回值比对。"""
    h = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(path: Path, spec: RemoteFile) -> list[str]:
    """返回校验未通过的原因；空列表表示通过。"""
    problems = []
    size = path.stat().st_size
    if spec.size is not None and size != spec.size:
        problems.append(f"大小不符：期望 {spec.size}，实际 {size}")
    if spec.sha256 is not None:
        actual = digest_file(path, "sha256")
        if actual != spec.sha256:
            problems.append(f"sha256 不符：期望 {spec.sha256}，实际 {actual}")
    if spec.git_blob_sha1 is not None:
        actual = git_blob_sha1(path)
        if actual != spec.git_blob_sha1:
            problems.append(f"git blob 哈希不符：期望 {spec.git_blob_sha1}，实际 {actual}")
    return problems


def download(url: str, dest: Path, spec: RemoteFile) -> tuple[float, str | None]:
    """流式下载到临时文件，校验通过后改名；返回 (耗时秒, Content-Length)。"""
    part = dest.with_name(dest.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    received = 0
    last_report = 0
    started = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT) as response, part.open("wb") as out:
            length = response.getheader("Content-Length")
            while chunk := response.read(CHUNK):
                out.write(chunk)
                received += len(chunk)
                if received - last_report >= PROGRESS_EVERY:
                    print(f"    {received >> 20} MiB", flush=True)
                    last_report = received
        problems = verify(part, spec)
        if problems:
            raise DownloadError("；".join(problems))
        part.replace(dest)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    return time.monotonic() - started, length


def ensure_file(
    spec: RemoteFile, raw_dir: Path, previous: dict[str, dict], *, force: bool, verify_only: bool
) -> dict:
    dest = raw_dir / spec.dataset / spec.path
    key = f"{spec.dataset}/{spec.path}"
    record = {
        "dataset": spec.dataset,
        "path": spec.path,
        "note": spec.note,
        "urls": list(spec.urls),
    }

    if dest.exists():
        problems = verify(dest, spec)
        if not problems and not force:
            print(f"[跳过] {key}（已存在且校验通过）")
            record.update(
                bytes=dest.stat().st_size,
                sha256=digest_file(dest, "sha256"),
                downloaded_from=previous.get(key, {}).get("downloaded_from"),
            )
            return record
        if verify_only:
            print(f"[失败] {key}：{'；'.join(problems) or '需要重新下载'}")
            raise DownloadError(key)
        dest.unlink()
    elif verify_only:
        print(f"[缺失] {key}")
        raise DownloadError(key)

    failures = []
    dest.parent.mkdir(parents=True, exist_ok=True)
    for url in spec.urls:
        for attempt in range(1, RETRIES + 1):
            started = time.monotonic()
            print(f"[下载] {key}  第 {attempt} 次  <- {url[:100]}", flush=True)
            try:
                elapsed, _ = download(url, dest, spec)
            except (
                urllib.error.URLError,
                http.client.HTTPException,
                TimeoutError,
                ConnectionError,
            ) as exc:  # 网络问题：同一地址重试
                spent = time.monotonic() - started
                failures.append(f"{url} -> {type(exc).__name__}: {exc}（{spent:.1f}s）")
                print(f"    失败（{spent:.1f}s）：{type(exc).__name__}: {exc}", file=sys.stderr)
                continue
            except DownloadError as exc:  # 校验不过：换下一个地址
                failures.append(f"{url} -> 校验失败：{exc}")
                print(f"    校验失败：{exc}", file=sys.stderr)
                break
            size = dest.stat().st_size
            print(f"[完成] {key}  {size / 1e6:.1f} MB，{elapsed:.1f}s", flush=True)
            record.update(bytes=size, sha256=digest_file(dest, "sha256"), downloaded_from=url)
            return record

    raise DownloadError(f"{key} 的所有下载地址均失败：\n  " + "\n  ".join(failures))


def zip_member_name(info: zipfile.ZipInfo) -> str:
    """还原压缩包里的中文文件名。

    未设置 UTF-8 标志（bit 11）时，zipfile 会把文件名按 cp437 解码成乱码。
    这里取回原始字节，依次尝试按 UTF-8、GBK 解码；都失败则保持原样。
    """
    if info.flag_bits & 0x800:
        return info.filename
    try:
        raw = info.filename.encode("cp437")
    except UnicodeEncodeError:
        return info.filename
    for encoding in ("utf-8", "gbk"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return info.filename


def extract_zip(zip_path: Path, dest: Path) -> dict:
    """解压到全新目录，拒绝越界的成员路径，返回成员数与总字节数。

    跳过打包时混入的 macOS 元数据（__MACOSX/、._ 开头的文件、.DS_Store）。
    若有效成员都位于同一个顶层目录下，则去掉这一层，避免出现 data_clean/data_clean/ 这样的嵌套。
    """
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    root = dest.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        bad = zf.testzip()
        if bad is not None:
            raise DownloadError(f"压缩包 CRC 校验失败：{bad}")
        entries, skipped = [], 0
        for info in zf.infolist():
            name = zip_member_name(info)
            parts = name.split("/")
            if (
                "__MACOSX" in parts
                or ".DS_Store" in parts
                or any(part.startswith("._") for part in parts)
            ):
                skipped += 1
                continue
            entries.append((info, name))

        top_levels = {name.split("/", 1)[0] for _, name in entries}
        if len(top_levels) == 1 and all("/" in name for _, name in entries):
            prefix = f"{next(iter(top_levels))}/"
        else:
            prefix = ""

        members = total = 0
        for info, name in entries:
            relative = name[len(prefix) :]
            if not relative:
                continue
            target = (dest / relative).resolve()
            if not target.is_relative_to(root):
                raise DownloadError(f"压缩包内路径越界，已拒绝解压：{info.filename}")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            members += 1
            total += info.file_size
    return {
        "archive": zip_path.name,
        "extracted_to": dest.name,
        "stripped_top_level": prefix.rstrip("/"),
        "skipped_macos_metadata": skipped,
        "members": members,
        "bytes": total,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data",
        help="数据目录（默认：项目下的 data/）",
    )
    parser.add_argument("--force", action="store_true", help="即使已存在也重新下载")
    parser.add_argument("--verify-only", action="store_true", help="只校验已有文件，不下载")
    parser.add_argument("--no-extract", action="store_true", help="不解压压缩包")
    args = parser.parse_args()

    raw_dir = args.data_dir / "raw"
    manifest_path = args.data_dir / "manifest.json"
    old_manifest = {}
    if manifest_path.exists():
        old_manifest = json.loads(manifest_path.read_text("utf-8"))
    previous = {f"{f['dataset']}/{f['path']}": f for f in old_manifest.get("files", [])}

    if not args.verify_only:
        raw_dir.mkdir(parents=True, exist_ok=True)

    started = time.monotonic()
    records, failures = [], []
    for spec in build_files():
        try:
            records.append(
                ensure_file(spec, raw_dir, previous, force=args.force, verify_only=args.verify_only)
            )
        except DownloadError as exc:
            failures.append(str(exc))

    archives = []
    if not args.verify_only and not failures and not args.no_extract:
        for dataset, name in (("medqa", "data_clean.zip"),):
            zip_path = raw_dir / dataset / name
            if zip_path.exists():
                info = extract_zip(zip_path, raw_dir / dataset / name.removesuffix(".zip"))
                archives.append({"dataset": dataset, **info})
                print(
                    f"[解压] {dataset}/{name} -> {info['extracted_to']}/（{info['members']} 个文件）"
                )

    if failures:
        print("\n以下文件处理失败：\n  " + "\n  ".join(failures), file=sys.stderr)
        return 1
    if not args.verify_only:
        content = {
            "datasets": {
                "openkg_diseasekg": {"page": OPENKG_PAGE},
                "medqa": {
                    "source": f"ModelScope {MODELSCOPE_REPO}",
                    "revision": MEDQA_REVISION,
                },
                "medqa_bigbio": {
                    "source": f"HuggingFace {BIGBIO_REPO}",
                    "revision": BIGBIO_REVISION,
                },
            },
            "files": sorted(records, key=lambda r: (r["dataset"], r["path"])),
            "archives": archives,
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
        print(
            f"\n共 {len(records)} 个文件，用时 {time.monotonic() - started:.1f}s，清单已写入 {manifest_path}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
