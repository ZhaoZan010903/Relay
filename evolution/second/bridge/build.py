"""Build independent C++20 supervisors. Only staged copies are transformed."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

from evolution.arena.build import (
    BASE,
    FROZEN,
    HASHES,
    REF,
    ROOT,
    SOURCE,
    edit,
    install,
    sha,
    team_streams,
)

HERE = Path(__file__).resolve().parent
DEST = BASE / "third-bridge"
LEARNER = HERE.parent / "learner" / "policy.hpp"
MAIN = BASE / "engine-speed28/v1"
RD = BASE / "rotation-repro"


def run(*args):
    subprocess.run([str(x) for x in args], check=True, cwd=DEST)


def patch_actor(f, sub):
    s = f.read_text()
    schema = "relay_schema::id" if sub else "spec.schema_id"
    raw = "x" if sub else "std::span<const float>(x.data(),spec.width)"
    resource = (
        "v2::Resources{RESOURCE_ENERGY,RESOURCE_COMBO_POINT}" if sub else "v2::resources(spec.resources)"
    )
    pure = "mode == mode_t::pure" if sub else 'mode == "pure"'
    candidates = (
        "direct, {}, {}, nullptr, candidates(et), 0"
        if sub
        else "std::span(foreground).first(spec.direct_end()), player_buffs, spec.dots, &projectiles, "
        "std::span(available(et)).first(spec.direct_end()), secondary_only"
    )
    s = edit(
        s,
        "  void begin()\n  {",
        f"""  void begin()
  {{
    ::v2::begin(p.sim->current_iteration,p.sim->max_time.total_seconds(),{schema},p);""",
    )
    capture = f"""if (::v2::needs_state(mask))
        ::v2::capture(p, {raw}, mask, ::{resource}, {candidates});"""
    if sub:
        anchor = "    const auto x = state( et, skills );"
        s = edit(s, anchor, anchor + "\n    " + capture)
        start = s.index("    if ( mode == mode_t::teacher )", s.index("  action_t* decide("))
        end = s.index("    else if ( mode == mode_t::pure )", start)
        teacher = s[start:end]
        s = s[:start] + "    " + s[end + 9 :]
        label = "      chosen = label = checked_label( result, skills, et );"
        s = edit(
            s, label, teacher[teacher.index("      result = native") : teacher.rindex("    }")] + label
        )
        expert = """auto* a=native(list,et);
        if (fixed_action(a)) return -1;
        try {return ::v2::annotation(checked_label(a,mask,et),a);}
        catch (const std::runtime_error&) {return -1;}"""
    else:
        anchor = "      observe( et, mask );"
        s = edit(s, anchor, anchor + "\n      " + capture)
        if "if ( same_time_opening( et ) )" in s:
            s = edit(
                s, "if ( same_time_opening( et ) )", "if ( !::v2::natural() && same_time_opening( et ) )"
            )
        expert = """for (auto& item: saved_rules) item.restore();
        p.visited_apls_=0;
        auto* a=native(list,et,nullptr);
        // Follow run_action_list routing in the clone, without advancing the event queue.
        std::uint64_t visited=0;
        while (a && a->name_str=="run_action_list") {
          auto* route=static_cast<run_action_list_t*>(a);
          if (!route->alist || (visited & route->alist->internal_id_mask)) return -1;
          visited|=route->alist->internal_id_mask;
          route->execute();
          p.visited_apls_=0;
          a=native(*route->alist,et,nullptr);
        }
        if (a && (is_fixed(a) ||
                 (a->name_str=="retarget" && a->target==p.target) ||
                 a->name_str=="retarget_auto_attack")) return -1;
        try {return ::v2::annotation(teacher_id(a,mask,et),a);}
        catch (const std::runtime_error&) {return -1;}"""
        path = f.with_name("control.inc")
        c = path.read_text()
        # The frozen controller removes tactical tests. Retain their ownership
        # outside the live action tree; restore them only inside expert children.
        c = (
            """  struct saved_rule {
    action_t* action;
    std::unique_ptr<expr_t> condition, target, interrupt, chain, cancel;
    action_t::target_if_mode_e target_mode;
    int chain_flag, interrupt_flag;
    bool swap_target=false;
    explicit saved_rule(action_t* a):action(a),condition(std::move(a->if_expr)),
      target_mode(a->target_if_mode),chain_flag(a->option.chain),interrupt_flag(a->option.interrupt) {}
    void restore() {
      action->if_expr.swap(condition);
      if (swap_target) action->target_if_expr.swap(target);
      std::swap(action->target_if_mode,target_mode);
      auto c=action->option.chain; action->option.chain=chain_flag; chain_flag=c;
      auto i=action->option.interrupt; action->option.interrupt=interrupt_flag; interrupt_flag=i;
      action->early_chain_if_expr.swap(chain);
      action->interrupt_if_expr.swap(interrupt);
      action->cancel_if_expr.swap(cancel);
    }
  };
  std::vector<saved_rule> saved_rules;
  saved_rule& keep(action_t* a) {
    for (auto& r:saved_rules) if(r.action==a) return r;
    return saved_rules.emplace_back(a);
  }
"""
            + c
        )
        c = edit(c, "action->if_expr.reset();", "keep(action);")
        c = edit(c, "sub->if_expr.reset();", "keep(sub);")
        for name, attr in [
            ("target", "target"),
            ("interrupt", "interrupt"),
            ("early_chain", "chain"),
            ("cancel", "cancel"),
        ]:
            c = c.replace(
                f"action->{name}_if_expr.reset();",
                f"keep(action).{attr}=std::move(action->{name}_if_expr);",
            )
        c = c.replace(
            "keep(action).target=std::move(action->target_if_expr);",
            "keep(action).swap_target=true; keep(action).target=std::move(action->target_if_expr);",
        )
        # Existing probes validate the class-specific action on the primary.
        # A target health gate can make an action available only on an add.
        # Keep legacy actors' action sets and random streams unchanged.
        team = f.parents[3].name == "team"
        extra = ", unsigned id" if team else ""
        arg = ", i" if team else ""
        signature = f"bool can_submit( action_t* a, execute_type et{extra} ) const"
        c = edit(c, signature, signature.replace(" ) const", ", player_t* enemy = nullptr ) const"))
        c = edit(
            c,
            "    probe_t scoped( *a, restore );",
            """    probe_t scoped( *a, restore );
    if (enemy) a->set_target(enemy);""",
        )
        c = edit(
            c,
            "mask_t legal_mask( execute_type et ) const",
            "mask_t legal_mask( execute_type et, mask_t& secondary_only ) const",
        )
        marker = f"      if ( can_submit( choices[ i ], et{arg} ) )\n        mask |= bit( i );"
        c = edit(
            c,
            marker,
            marker
            + """
      else if ((mode=="teacher" || ::v2::target_policy()) && choices[i] &&
               ((p.specialization()==MONK_WINDWALKER && spec.actions[i]=="touch_of_death") ||
                (p.specialization()==DEATH_KNIGHT_UNHOLY && spec.actions[i]=="soul_reaper"))) {
        auto* a=choices[i];
        if (p.target && !a->target_ready(p.target))
          for (auto* enemy:p.sim->target_non_sleeping_list)
            if (enemy!=p.target && enemy->is_enemy() && !enemy->is_sleeping() &&
                a->target_ready(enemy) && can_submit(a,et"""
            + arg
            + """,enemy)) {
              mask |= bit(i);
              secondary_only |= bit(i);
              break;
            }
      }""",
        )
        s = edit(
            s,
            "      mask = legal_mask( et );",
            """      mask_t secondary_only = 0;
      mask = legal_mask( et, secondary_only );""",
        )
        c = edit(
            c,
            """if ( selected->target && selected->target->is_enemy() && selected->target != p.target )
        selected->set_target( p.target );""",
            "::v2::aim(p,*selected,id);",
        )
        path.write_text(c)
        s = edit(
            s,
            "  void begin()",
            """  bool prefix_active=false;
  void begin()""",
        )
        marker = (
            "    ::v2::begin(p.sim->current_iteration,p.sim->max_time.total_seconds(),spec.schema_id,p);"
        )
        s = edit(
            s,
            marker,
            marker
            + """
    if (mode=="pure" && ::v2::delayed() && !prefix_active) {
      for(auto& item:saved_rules) item.restore();
      prefix_active=true;
    }""",
        )
        marker = '    if ( mode == "observe" || !started )'
        s = edit(
            s,
            marker,
            """    if (!started) return native(list,et,context);
    if (context && mode=="pure" && ::v2::delayed() && !prefix_active) return nullptr;
    if (::v2::prefix(p,mode=="observe"))""",
        )
        marker = "    if ( evaluating )"
        s = edit(
            s,
            marker,
            """    if (prefix_active) {
      for(auto& item:saved_rules) item.restore();
      prefix_active=false;
      if(context) return nullptr;
    }
"""
            + marker,
        )
        s = s.replace(
            "if ( &list != p.default_action_list )",
            "if ( &list != p.default_action_list && !::v2::delayed() )",
        )
        s = s.replace("utility( list, et, 0 )", "utility( *p.default_action_list, et, 0 )")
    if sub:
        s = edit(
            s,
            "!relay || relay->mode == relay_agent_t::mode_t::observe || relay->inside || context",
            "!relay || relay->inside || context || ::v2::prefix(*this,relay->mode==relay_agent_t::mode_t::observe)",
        )

    line = next(l for l in s.splitlines() if "chosen = policy.choose(" in l)
    uniform = "uniform" if sub else "draw"
    s = edit(
        s,
        line,
        f"""      if (std::has_single_bit(mask) && !::v2::needs_state(mask))
        chosen=std::countr_zero(mask);
      else {{
        if (!policy.logits(::v2::features(),::v2::prior()))
          throw std::runtime_error("prior logits");
        chosen=::v2::choose(policy.num_actions(),mask,temperature,{uniform},logp,[&]() -> ::v2::Decision {{
          {expert}
        }});
      }}""",
    )
    rec = next(l for l in s.splitlines() if l.startswith("    record( "))
    s = edit(s, rec, f"    ::v2::commit(p,result,chosen,mask,logp,!({pure}));\n" + rec)
    f.write_text(s)
    f = f if sub else f.with_name("io.inc")
    s = f.read_text()
    if f.parents[3].name == "team":
        s = edit(
            s,
            "    const double damage = range::accumulate( p.sim->target_list, 0.0, &player_t::iteration_dmg_taken );",
            "    const double damage = ::v2::raid_damage(p);",
        )
    field = "dealt" if sub else "damage"
    line = next(
        l
        for l in s.splitlines()
        if f" {field} = " in l
        and ("const auto" in l or "const double" in l)
        and ("damage()" in l or "accumulate" in l or "raid_damage" in l)
    )
    f.write_text(edit(s, line, line + f"\n    ::v2::finish(p,::{resource},duration,{field});"))


def flags(sub):
    return (
        json.load(open(BASE / "relay-counter01/inputs.json"))["flags"]
        if sub
        else (
            json.load(open(MAIN / "main.json"))["flags"] + ['-DSC_GIT_BRANCH="HEAD"', '-DSC_GIT_REV=""']
        )
    )


def stage(group):
    dest = DEST / group
    dest.mkdir(exist_ok=True, parents=True)
    sub = group == "sub"
    if group == "core":
        shutil.copytree(
            BASE / "relay-aligned-v43a/source/engine/player", dest / "engine/player", dirs_exist_ok=True
        )
    elif sub:
        original = RD / "source/engine/class_modules"
        shutil.copytree(original / "relay", dest / "engine/class_modules/relay", dirs_exist_ok=True)
        shutil.copyfile(original / "sc_rogue.cpp", dest / "engine/class_modules/sc_rogue.cpp")
    else:
        shutil.copytree(SOURCE / "profiles", dest / "profiles", dirs_exist_ok=True)
        for rel in ("engine/player/player.cpp", "engine/buff/buff.cpp"):
            (dest / rel).parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(SOURCE / rel, dest / rel)
        generated = dest / "engine/player/relay_generic"
        if generated.exists():
            shutil.rmtree(generated)
        recipes = FROZEN / "study-recipes"
        install.install(
            dest,
            version="v3" if group == "extra" else "v3.1",
            extra_dir=recipes if group == "extra" else None,
            team_dir=recipes if group == "team" else None,
        )
    folder = dest / "engine" / ("class_modules" if sub else "player")
    patch_actor(folder / ("relay" if sub else "relay_generic") / "agent.inc", sub)
    src = folder / ("sc_rogue.cpp" if sub else "player.cpp")
    origin = (RD / "source" if sub else SOURCE) / folder.relative_to(dest)
    print("compile", group, flush=True)
    run(
        *flags(sub),
        "-iquote",
        origin,
        "-include",
        HERE / "decision.hpp",
        "-c",
        src,
        "-o",
        dest / "agent.o",
    )


def compile_sim(group):
    sub = group == "sub"
    sim = (RD / "source" if sub else SOURCE) / "engine/sim/sim.cpp"
    s = sim.read_text()
    if group == "team":
        s = team_streams.transform(s)
    marker = "  confidence_estimator = rng::stdnormal_inv( 1.0 - ( 1.0 - confidence ) / 2.0 );"
    s = edit(
        s,
        marker,
        """  if (std::getenv("RELAY_FIXED_LAG"))
    queue_lag.stddev = gcd_lag.stddev = channel_lag.stddev = world_lag.stddev = 0_ms;
"""
        + marker,
    )
    dest = DEST / group
    (dest / "sim.cpp").write_text(s)
    run(*flags(sub), "-iquote", sim.parent, "-c", dest / "sim.cpp", "-o", dest / "sim.o")


def common():
    run("c++", "-std=c++20", "-O2", "-c", HERE / "dispatch.cpp", "-o", "dispatch.o")
    run("c++", "-std=c++20", "-O3", "-ffp-contract=off", "-c", HERE / "head.cpp", "-o", "head.o")


def runtime(sub=False, *, mechanisms=True):
    from .mechanism_build import compile_mechanism

    target = "runtime-sub.o" if sub else "runtime.o"
    run(*flags(sub), "-c", HERE / "runtime.cpp", "-o", target)
    if mechanisms:
        compile_mechanism(DEST, SOURCE, RD, flags(sub), sub)


def link(group):
    from .mechanism_build import mechanism_objects

    sub = group == "sub"
    dest = DEST / group
    sim = DEST / ("core" if group == "extra" else group) / "sim.o"
    lib = (RD / "objects" if sub else BASE / "relay-exercise-native") / "engine/libengine.a"
    main = MAIN / "sc_main.o"
    assert sha(main) == "15c42e8dacb2a1cb3b7eed00ceac26627a29435af26fa296acf7d97986c47893"
    objects = [
        main,
        DEST / "dispatch.o",
        DEST / "head.o",
        DEST / ("runtime-sub.o" if sub else "runtime.o"),
        dest / "agent.o",
        sim,
        *mechanism_objects(DEST, sub),
        lib,
    ]
    exe = DEST / ("simc-" + group)
    staged = exe.with_suffix(".partial")
    run(flags(sub)[0], "-static", *objects, "-o", staged)
    staged.replace(exe)
    record = {
        "binary": sha(exe),
        "ref": HASHES[group],
        "lib": sha(lib),
        "files": {
            str(f.relative_to(ROOT)): sha(f)
            for f in [
                *objects,
                LEARNER,
                HERE / "build.py",
                HERE / "dispatch.cpp",
                HERE / "runtime.cpp",
                HERE / "head.cpp",
                HERE / "decision.hpp",
                HERE / "targets.inc",
                *sorted(HERE.glob("mechanism*.*")),
                *sorted((dest / "engine").rglob("*.inc")),
            ]
        },
    }
    (dest / "receipt.json").write_text(json.dumps(record, indent=2) + "\n")
    print("built", group, record["binary"][:12], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--only", choices=["agents", "link", "sim", "runtime", "decision", "head"])
    p.add_argument("groups", nargs="*")
    args = p.parse_args()
    DEST.mkdir(exist_ok=True, parents=True)
    groups = args.groups or ["core", "extra", "team", "sub"]
    if args.only in (None, "link", "runtime", "decision", "head"):
        common()
    if args.only in (None, "runtime", "decision"):
        if any(g != "sub" for g in groups):
            runtime(False, mechanisms=args.only != "decision")
        if "sub" in groups:
            runtime(True, mechanisms=args.only != "decision")
    for g in groups:
        assert g in REF and sha(FROZEN / "bin" / REF[g]) == HASHES[g]
        if args.only in (None, "agents"):
            stage(g)
        if args.only in (None, "sim") and g != "extra":
            compile_sim(g)
        if g == "extra" and args.only in (None, "sim") and not (DEST / "core/sim.o").exists():
            (DEST / "core").mkdir(exist_ok=True)
            compile_sim("core")
        if args.only in (None, "link", "runtime", "decision", "head"):
            link(g)
