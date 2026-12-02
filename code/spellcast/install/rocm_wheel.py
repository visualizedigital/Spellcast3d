"""Check the ABI used to build/install Spellcast's HIP wheels and their embedded code objects."""
import json
import platform
import struct
import sys
import zipfile
from pathlib import Path

# llvm/BinaryFormat/ELF.h, EF_AMDGPU_MACH_AMDGCN_GFX1201.
ELF_MACHINE = {"gfx1201": 0x4e}


def validate_abi(manifest, arch):
    import torch

    actual = (sys.implementation.cache_tag, sys.platform, platform.machine(), str(torch.__version__),
              torch.compiled_with_cxx11_abi(), arch)
    expected = ("cpython-311", "linux", "x86_64", manifest["torch"], manifest["cxx11_abi"], manifest["arch"])
    if not torch.version.hip or actual != expected:
        raise ValueError(f"HIP wheel ABI mismatch: expected {expected}, found {actual} (HIP {torch.version.hip})")


def targets(data):
    """Target IDs of AMD ELF code objects in Clang offload bundles."""
    magic = b"__CLANG_OFFLOAD_BUNDLE__"
    found = set()
    offset = data.find(magic)
    while offset >= 0:
        header = offset + len(magic)
        count, = struct.unpack_from("<Q", data, header)
        cursor = header + 8
        for _ in range(count):
            start, size, length = struct.unpack_from("<QQQ", data, cursor)
            cursor += 24
            target = data[cursor:cursor + length].decode("ascii")
            cursor += length
            if "-amdgcn-amd-amdhsa--" in target:
                start += offset
                arch = target.split("--")[-1].split(":")[0]
                if size < 64 or start + size > len(data) or data[start:start + 6] != b"\x7fELF\x02\x01":
                    raise ValueError("Missing little-endian ELF64 code object for " + target)
                machine, = struct.unpack_from("<H", data, start + 18)
                flags, = struct.unpack_from("<I", data, start + 48)
                if machine != 224 or flags & 0xff != ELF_MACHINE.get(arch):
                    raise ValueError(f"Unsupported ELF targets: {target}, e_machine={machine}, e_flags={flags:#x}")
                found.add(arch)
        offset = data.find(magic, cursor)
    return found


def validate_wheel(path, arch):
    with zipfile.ZipFile(path) as archive:
        extensions = [n for n in archive.namelist() if n.endswith(".so")]
        # CuMesh's xatlas binding runs on the CPU.
        gpu_extensions = [n for n in extensions if not n.startswith("cumesh/_cumesh_xatlas.")]
        if not gpu_extensions:
            raise ValueError(f"{path.name}: missing HIP extension")
        for member in gpu_extensions:
            found = targets(archive.read(member))
            if found != {arch}:
                raise ValueError(f"{path.name}: {member} targets {sorted(found)}, expected {arch}")


if __name__ == "__main__":
    manifest = json.loads(Path(__file__).with_name("rocm-wheels.json").read_text())
    validate_abi(manifest, sys.argv[1])
    for name in sys.argv[2:]:
        validate_wheel(Path(name), manifest["arch"])
