"""Create four stand-alone, fork-based C++20 workers from the pinned local build.
Only copies in build/arena are instrumented. Golden simulation objects remain read-only.
"""

from pathlib import Path
import hashlib, json, subprocess, shutil, sys
from engine_bridge.generic import install
from rotation_lab import team_streams

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT / "build"
SOURCE = BASE / "relay-simc-src"
DEST = BASE / "arena"
FROZEN = ROOT / "out/benchmark"
REF = dict(
    core="simc-generic-v4.3a", sub="simc-v2", extra="simc-generic-v3-extra", team="simc-generic-v3.1-team"
)
HASHES = dict(
    core="0daddaa265eb5a201fe431d5839be0823d1fc24320dbc39ba0333d6810aad73c",
    sub="7427e8814d8e1fe91f4b84ba05ce3d8fb7b72a615d11ace441fda06253c4d69e",
    extra="d4e0a27b37587be65f3ca59c16f8d1a1218cf167f091cd19e926f2b1d9313c0c",
    team="ad32f7850a3acafe38f99ee3afbe0d03c15596c628c8b7a90bddf84184bd6bbc",
)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def edit(s, a, b):
    if s.count(a) != 1:
        raise ValueError(f"not unique {a}")
    return s.replace(a, b)


def patch_actor(f, sub):
    s = f.read_text()
    expr = "x" if sub else "std::span<const float>( x.data(), spec.width )"
    choose = next(l for l in s.splitlines() if "chosen = policy.choose(" in l)
    s = edit(
        s,
        choose,
        choose
        + f"""
      if (collecting)
        chosen = ::arena::log().branch_at(p.sim->current_iteration, {expr}, mask, chosen,
                                          p.sim->max_time.total_seconds(), policy);""",
    )
    rec = next(l for l in s.splitlines() if l.startswith("    record( "))
    s = edit(
        s,
        rec,
        f"    if (collecting) ::arena::log().trace(p.sim->current_iteration, {expr}, mask, chosen, logp);\n"
        + rec,
    )
    f.write_text(s)
    f = f if sub else f.with_name("io.inc")
    s = f.read_text()
    field = "dealt" if sub else "damage"
    item = next(
        l
        for l in s.splitlines()
        if f" {field} = " in l
        and ("const auto" in l or "const double" in l)
        and ("damage()" in l or "accumulate" in l)
    )
    f.write_text(edit(s, item, item + f"\n    ::arena::log().finish(duration, {field});"))


def worker():
    src = (ROOT / "engine_bridge/throughput/worker.cpp").read_text()
    src = edit(
        src, 'fs::path( profile ).filename() == "G0.simc"', 'fs::path( profile ).extension() == ".simc"'
    )
    src = edit(src, 'record == "scores" ||', 'record == "cf" || record == "learn" || record == "scores" ||')
    src = edit(
        src,
        "    args.push_back( profile );",
        """    args.push_back( profile );
    if (fs::path(profile).parent_path().filename()=="evoker_augmentation")
      for (const auto* ally: {"MID2_Rogue_Subtlety.simc","MID2_Warrior_Fury.simc",
                               "MID2_Mage_Frost.simc","MID2_Hunter_Beast_Mastery.simc"})
       { auto file=fs::path(profile).parent_path() / ally;
         check(fs::is_regular_file(file)); args.push_back(file.string()); }""",
    )
    src = edit(
        src,
        '    if ( mode == "off" ) return;',
        """    if ( mode == "off" ) return;
    if ( record == "cf" || record == "learn" ) {
      check((mode=="pure" || (record=="learn" && mode=="teacher")) &&
            number<std::uint64_t>(seed) >= 30000000000ULL && number<std::uint64_t>(seed) < 60000000000ULL &&
            (record!="cf" || number<float>(temperature)==0));
      option("RELAY_ARENA", record);
    }""",
    )
    return src


def run(*cmd):
    subprocess.run([str(x) for x in cmd], check=True, cwd=DEST)


def make(group):
    dest = DEST / group
    dest.mkdir(exist_ok=True, parents=True)
    sub = group == "sub"
    rd = BASE / "rotation-repro"
    if group == "core":
        shutil.copytree(
            BASE / "relay-aligned-v43a/source/engine/player", dest / "engine/player", dirs_exist_ok=True
        )
    elif sub:
        original = rd / "source/engine/class_modules"
        shutil.copytree(original / "relay", dest / "engine/class_modules/relay", dirs_exist_ok=True)
        shutil.copyfile(original / "sc_rogue.cpp", dest / "engine/class_modules/sc_rogue.cpp")
    else:
        shutil.copytree(SOURCE / "profiles", dest / "profiles", dirs_exist_ok=True)
        for rel in ("engine/player/player.cpp", "engine/buff/buff.cpp"):
            (dest / rel).parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(SOURCE / rel, dest / rel)
        recipes = FROZEN / "study-recipes"
        install.install(
            dest,
            version="v3" if group == "extra" else "v3.1",
            extra_dir=recipes if group == "extra" else None,
            team_dir=recipes if group == "team" else None,
        )
    folder = dest / "engine" / ("class_modules" if sub else "player")
    patch_actor(folder / ("relay" if sub else "relay_generic") / "agent.inc", sub)
    main = BASE / "engine-speed28/v1"
    meta = json.load(open(main / "main.json"))
    assert (
        sha(main / "sc_main.o")
        == meta["object"]
        == "15c42e8dacb2a1cb3b7eed00ceac26627a29435af26fa296acf7d97986c47893"
    )
    assert sha(FROZEN / "bin" / REF[group]) == HASHES[group]
    flags = meta["flags"] + ['-DSC_GIT_BRANCH="HEAD"', '-DSC_GIT_REV=""']
    if sub:
        flags = json.load(open(BASE / "relay-counter01/inputs.json"))["flags"]
    compilefile = folder / ("sc_rogue.cpp" if sub else "player.cpp")
    originaldir = (rd / "source" if sub else SOURCE) / folder.relative_to(dest)
    print("compile", group, flush=True)
    run(
        *flags,
        "-iquote",
        originaldir,
        "-include",
        HERE / "decision.hpp",
        "-c",
        compilefile,
        "-o",
        dest / "agent.o",
    )
    objs = [dest / "agent.o"]
    if group == "team":
        sim = SOURCE / "engine/sim/sim.cpp"
        (dest / "sim.cpp").write_text(team_streams.transform(sim.read_text()))
        run(*flags, "-iquote", sim.parent, "-c", dest / "sim.cpp", "-o", dest / "team-sim.o")
        objs.append(dest / "team-sim.o")
    lib = (rd / "objects" if sub else BASE / "relay-exercise-native") / "engine/libengine.a"
    out = DEST / ("simc-" + group)
    run(flags[0], main / "sc_main.o", DEST / "dispatch.o", *objs, lib, "-o", out)
    record = dict(
        binary=sha(out),
        ref=HASHES[group],
        lib=sha(lib),
        files={
            f.name: sha(f)
            for f in [HERE / "decision.hpp", Path(__file__), DEST / "dispatch.cpp", compilefile, *objs]
        },
    )
    (dest / "receipt.json").write_text(json.dumps(record, indent=2) + "\n")
    print("built", group, record["binary"][:12], flush=True)


if __name__ == "__main__":
    DEST.mkdir(exist_ok=True, parents=True)
    (DEST / "dispatch.cpp").write_text(worker())
    run("c++", "-std=c++20", "-O2", "-c", "dispatch.cpp", "-o", "dispatch.o")
    for group in sys.argv[1:] or ["extra", "team", "core", "sub"]:
        make(group)
