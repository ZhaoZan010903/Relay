"""Instrument copies of three pinned SimC class modules for the third bridge.

The additional .o files precede libengine.a at link time. No original source,
header, archive, precompiled header, or exported class layout is changed.
"""
from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
PINNED = {
    "rogue": "e698623439e32c79653e94fc4704532ac28f6f730887eec005ea9b09aff57a18",
    "death_knight": "8be3ba7accf9107d084bb6b794ccddc92fc1e5e58d52a79511b739d9bb253ea2",
    "shaman": "eb454129d035d4241a9e1f672cc6f72b9cff62b567b4e269f2be3fcbf6c6a726",
}


def change(s, anchor, replacement, count=1):
    if s.count(anchor) != count:
        raise ValueError(f"SimC source mismatch for {anchor!r}")
    return s.replace(anchor, replacement)


def after(s, anchor, hook):
    return change(s, anchor, anchor + "\n" + hook)


def trigger(s, actor, buff, key, args="", count=1):
    # Preserve each native call, its return value and its place in the event sequence.
    call = f"{buff}->trigger({args})"
    return change(
        s, call + ";",
        f"::v2::mechanics::trigger({actor}, {buff}, ::v2::mechanics::{key}_procs, "
        f"::v2::mechanics::{key}_overflow, [&]{{ return {call}; }});", count,
    )


def rogue(s):
    s = after(s, '    executed = true;\n    sim->print_log( "{} performs {}", *player, *this );',
              "    ::v2::mechanics::add(player, ::v2::mechanics::apply_poison);")
    s = after(
        s, "    proc_dot->execute();",
        "    ::v2::mechanics::poison(player, ::v2::mechanics::deadly_hits, sim->current_time().total_seconds());",
    )
    s = after(s, "      proc_instant->execute();",
              "      ::v2::mechanics::add(player, ::v2::mechanics::deadly_instant);")
    anchor = "      td( state->target )->debuffs.amplifying_poison->trigger();"
    s = change(s, anchor, """      auto* relay_amp = td( state->target )->debuffs.amplifying_poison;
      const bool relay_full = relay_amp->at_max_stacks();
      if (relay_amp->trigger()) {
        ::v2::mechanics::poison(player, ::v2::mechanics::amplifying_hits, sim->current_time().total_seconds());
        ::v2::mechanics::add(player, ::v2::mechanics::amplifying_overflow, relay_full);
      }""")
    s = after(s, "        tdata->debuffs.amplifying_poison->decrement( consume_stacks );",
              "        ::v2::mechanics::add(player, ::v2::mechanics::amplifying_spent, consume_stacks);")
    s = after(s, "      td( state->target )->debuffs.wound_poison->trigger();",
              "      ::v2::mechanics::add(player, ::v2::mechanics::poison_wound_hits);")
    s = after(s, "    if ( is_lethal && state->result_amount > 0 )\n    {",
              '      if (name_str=="instant_poison") ::v2::mechanics::add(player, ::v2::mechanics::poison_instant_hits);')
    return s


def death_knight(s):
    s = after(s, "  buffs.killing_machine->trigger();", """  ::v2::mechanics::add(this, ::v2::mechanics::km_procs);
  ::v2::mechanics::add(this, ::v2::mechanics::km_overflow, wasted);""")
    s = after(s, "    buffs.killing_machine->decrement( decrement_count );",
              "    ::v2::mechanics::add(this, ::v2::mechanics::km_spent, decrement_count);")
    s = trigger(s, "player", "p()->buffs.rime", "rime", count=2)
    s = trigger(s, "player", "p()->buffs.rime", "rime", " 1, buff_t::DEFAULT_VALUE(), 1.0 ")
    s = after(s, "      p()->buffs.rime->decrement();",
              "      ::v2::mechanics::add(player, ::v2::mechanics::rime_spent);")
    s = after(s, "    runes->dk->procs.ready_rune->occur();",
              "    ::v2::mechanics::add(runes->dk, ::v2::mechanics::runes_filled);")
    s = after(s, "      rune = _runes.first_regenerating_rune();",
              "    ::v2::mechanics::add(this, rune ? ::v2::mechanics::runes_granted : ::v2::mechanics::runes_overflow);")
    return after(s, "    _runes.consume( as<int>( amount ) );",
                 "    ::v2::mechanics::add(this, ::v2::mechanics::runes_spent, amount);")


def shaman(s):
    s = after(s, "  buff.maelstrom_weapon->trigger( stacks );", """  ::v2::mechanics::add(this, ::v2::mechanics::mw_gained, stacks_added);
  ::v2::mechanics::add(this, ::v2::mechanics::mw_overflow, overflow);""")
    s = change(s, "    buff.maelstrom_weapon->decrement( stacks );", """    const int relay_before = buff.maelstrom_weapon->check();
    buff.maelstrom_weapon->decrement( stacks );
    ::v2::mechanics::add(this, ::v2::mechanics::mw_spent, relay_before - buff.maelstrom_weapon->check());""")
    for name, key in (("stormsurge", "surge"), ("stormblast", "blast")):
        s = trigger(s, "player", f"p()->buff.{name}", key)
        s = change(s, f"      p()->buff.{name}->consume( this, 1 );",
                   f"      if (p()->buff.{name}->consume(this, 1)) "
                   f"::v2::mechanics::add(player, ::v2::mechanics::{key}_spent);")
    for flag in ("true", "false"):
        line = f"p()->cooldown.strike->reset( {flag} );"
        s = change(s, line, f"""::v2::mechanics::add(player, ::v2::mechanics::strike_resets, p()->cooldown.strike->ongoing());
      {line}""")
    for actor, prefix, count in (("player", "p()->", 1), ("p", "p->", 1), ("this", "", 3)):
        # The unqualified three calls have the same suffix as the qualified ones.
        if prefix:
            s = trigger(s, actor, f"{prefix}buff.tempest", "tempest")
        else:
            for indent in (6, 2):
                call = " " * indent + "buff.tempest->trigger();"
                s = change(s, "\n" + call, "\n" + " " * indent +
                           "::v2::mechanics::trigger(this, buff.tempest, ::v2::mechanics::tempest_procs, "
                           "::v2::mechanics::tempest_overflow, [&]{ return buff.tempest->trigger(); });",
                           2 if indent == 6 else 1)
    s = change(s, "    p()->buff.tempest->decrement();", """    ::v2::mechanics::add(player, ::v2::mechanics::tempest_spent, p()->buff.tempest->check() > 0);
    p()->buff.tempest->decrement();""")
    s = change(s, "  if ( buff.hot_hand->trigger() && attack->proc_hh )", """  const bool relay_hot_hand = buff.hot_hand->trigger();
  ::v2::mechanics::add(this, ::v2::mechanics::hot_hand_procs, relay_hot_hand);
  if ( relay_hot_hand && attack->proc_hh )""")
    s = after(s, "      buff.hot_hand->trigger( 1, buff_t::DEFAULT_VALUE(), 1.0,\n"
                 "        buff.whirling_fire->data().effectN( 1 ).time_value() );",
              "      ::v2::mechanics::add(this, ::v2::mechanics::hot_hand_procs, buff.hot_hand->check() > 0);")
    for name, actor, key in (("cooldown.strike", "this", "strike_cdr"),
                             ("cooldown.lava_lash", "this", "lash_cdr"),
                             ("p()->cooldown.lava_lash", "player", "lash_cdr"),
                             ("buff.hot_hand", "this", "hot_hand_extension")):
        method = "extend_duration" if key == "hot_hand_extension" else "adjust"
        start = f"{name}->{method}("
        offsets = []
        for line in s.splitlines(keepends=True):
            if line.lstrip().startswith(start):
                offsets.append(s.index(line))
        if len(offsets) != (2 if method == "extend_duration" else 1):
            raise ValueError(f"unexpected cooldown hooks: {start}")
        for offset in sorted(offsets, reverse=True):
            end = s.index(";", offset) + 1
            line = s[offset:end].strip()
            s = s[:offset] + f"    ::v2::mechanics::duration_change({actor}, {name}, ::v2::mechanics::{key}, [&]{{ {line} }});" + s[end:]
    return s


def instrument(source, name):
    if name not in PINNED or hashlib.sha256(source).hexdigest() != PINNED[name]:
        raise ValueError(f"unexpected SimC class implementation: {name}")
    edit = {"rogue": rogue, "death_knight": death_knight, "shaman": shaman}[name]
    return ('#include "mechanism_state.hpp"\n' + edit(source.decode())
            + f'\n#include "mechanism_{name}.inc"\n')


def mechanism_objects(dest, sub=False):
    if sub:
        return [dest / "mechanism-sub.o"]
    return [dest / "mechanism.o", *(dest / f"mechanism-{name}.o" for name in PINNED)]


def compile_mechanism(dest, source, rd, flags, sub=False):
    """Use the same ABI and flags as runtime.cpp. The old subtlety build is separate."""
    del rd
    objects = mechanism_objects(dest, sub)
    inputs = [HERE / "mechanism.cpp"]
    folder = source / "engine/class_modules"
    options = [*flags, "-iquote", HERE, "-iquote", folder]
    if sub:
        options.append("-DRELAY_MECHANISM_SUB")
    else:
        for name in PINNED:
            src = (folder / f"sc_{name}.cpp").read_bytes()
            staged = dest / f"mechanism-{name}.cpp"
            content = instrument(src, name)
            if not staged.exists() or staged.read_text() != content:
                staged.write_text(content)
            inputs.append(staged)
    for src, obj in zip(inputs, objects, strict=True):
        print("compile", obj.name, flush=True)
        tmp = obj.with_suffix(".o.tmp")
        subprocess.run([*options, "-c", src, "-o", tmp], check=True, cwd=dest)
        tmp.replace(obj)
