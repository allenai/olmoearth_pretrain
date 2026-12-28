import base64
import collections
import random
import sys

exp = sys.argv[1]  # joint | tes
subs = [l.strip() for l in open(f"{exp}_subs.txt") if l.strip()]
hosts = [l.strip() for l in open("hosts.txt") if l.strip()]
rng = random.Random(f"{exp}-h5")
b = lambda f: base64.b64encode(open(f, "rb").read()).decode()
ROOT, GROUP, SHARD = b("root_wait.sh"), b("group.sh"), b("shard.sh")
by = collections.defaultdict(list)
for s in subs:
    by[s.split("/")[1]].append(s)


def task(name, script, env):
    e = "".join(f'\n      - name: {k}\n        value: "{v}"' for k, v in env.items())
    return f"""  - name: {name}
    image: {{beaker: 01K5728439CMNVHR135MQ2K55N}}
    command: [bash, -c, "echo {script} | base64 -d > /tmp/r.sh && bash /tmp/r.sh"]
    envVars:
      - name: PYTHONUNBUFFERED
        value: "1"{e}
    datasets:
      - {{mountPath: /weka/dfive-default, source: {{weka: dfive-default}}}}
      - {{mountPath: /code, source: {{beaker: 01M621FW85FMDG0XBY67872J39}}}}
    context: {{priority: urgent, preemptible: true}}
    constraints: {{hostname: [{rng.choice(hosts)}]}}
"""


for p, ss in sorted(by.items()):
    O = f"/weka/dfive-default/gabrielt/geoselect/olmoearth/{exp}_{p}"
    ts = [
        task(
            f"conv-{exp}-{p}-{s.split('/')[-1]}",
            ROOT,
            (
                {"O": O, "SUB": s, "WAIT_S1": 1}
                if s.endswith("pass0/p04")
                else {"O": O, "SUB": s}
            ),
        )
        for s in ss
    ]
    if len(ss) >= 10:
        ts += [
            task(
                f"h5-{exp}-{p}-shard{i}", SHARD, {"O": O, "NROOTS": len(ss), "SHARD": i}
            )
            for i in range(8)
        ]
    else:
        ts += [task(f"h5-{exp}-{p}", GROUP, {"O": O, "NROOTS": len(ss)})]
    open(f"h5_{exp}_{p}.yaml", "w").write(
        f'version: v2\nbudget: ai2/atec-olmoearth\ndescription: "GeoSelect {exp} export -> tiles -> h5, group {p} ({len(ss)} roots, CPU-only)"\ntasks:\n'
        + "".join(ts)
    )
    print(f"h5_{exp}_{p}.yaml", len(ss), "roots", "sharded" if len(ss) >= 10 else "")
