#!/usr/bin/env python3
"""Rewrite the storage model of upstream's WGSL typed-function printer.

Upstream keeps every array value in one shared workspace (`rmc_work`) at a
frame-relative cell and passes arrays as cell indices. A GPU compiler cannot keep
such a workspace in registers, which measured 8x slower on a hand-written kernel.

Here every array value is its own function-local `array<T, N>`:
  * inside a function an array name (sN, rN, oN) is a pointer to that local;
  * array inputs and outputs both pass as pointers, so a call copies nothing;
  * an input that is also an output of the same call (a fold carry) is read
    through a temporary copy, because WGSL forbids aliased pointer arguments
    when one of them is written.

Each edit is an exact replacement that must match once, so a change in the
upstream template stops the build instead of silently producing a wrong printer.
"""
import re
import sys
from pathlib import Path

def edit(text, old, new, count=1):
    found = text.count(old)
    if found != count:
        sys.exit(f"patch_locals: expected {count} match(es), found {found}, for:\n{old}")
    return text.replace(old, new)

target = Path(sys.argv[1])

# ---- typed_functions.jinja -------------------------------------------------
path = target / "typed_functions.jinja"
t = path.read_text()

t = edit(t, '''{%- macro tag(ty) -%}''',
'''{#- The local storage type of an array value. -#}
{%- macro atype(ty) -%}array<{{ wtype(ty) }}, {{ ty.scalar_count }}>{%- endmacro %}

{%- macro tag(ty) -%}''')
t = edit(t, '''{%- if is_array(ty) -%}rmc_ld{{ tag(ty) }}({{ name }} + {{ k }})''',
            '''{%- if is_array(ty) -%}(*{{ name }})[{{ k }}]''')
t = edit(t, '''{%- if is_array(ty) -%}rmc_st{{ tag(ty) }}({{ name }} + {{ k }}, {{ value }});''',
            '''{%- if is_array(ty) -%}(*{{ name }})[{{ k }}] = {{ value }};''')
t = edit(t, '''for (var k = 0u; k < {{ ty.scalar_count }}u; k++) { rmc_work[{{ dst }} + k] = rmc_work[{{ src }} + k]; }''',
            '''*{{ dst }} = *{{ src }};''')
# Array inputs pass their pointer, or a temporary's when the call also writes them.
t = edit(t, '''{% for value in inputs %}, r{{ value }}{% endfor %}''',
            '''{% for value in inputs %}, {% if value in outputs and is_array(program.register_types[value]) %}t{{ value }}{% else %}r{{ value }}{% endif %}{% endfor %}''')
t = edit(t, '''{%- macro status(call) -%}
{ let status = {{ call }}; if (status != 0) { return status; } }''',
'''{#- Copies of the array inputs a call also writes. -#}
{%- macro temps(program, inputs, outputs) -%}
{% for value in inputs if value in outputs and is_array(program.register_types[value]) %}var t{{ value }}_v = *r{{ value }}; let t{{ value }} = &t{{ value }}_v; {% endfor %}
{%- endmacro %}

{%- macro status(call, prelude="") -%}
{ {{ prelude }}let status = {{ call }}; if (status != 0) { return status; } }''')
t = edit(t, '''arguments(program, op.captures, op.destinations) ~ ")") }}''',
            '''arguments(program, op.captures, op.destinations) ~ ")", temps(program, op.captures, op.destinations)) }}''', 2)
t = edit(t, '''arguments(program, op.arguments, op.destinations) ~ ")") }}''',
            '''arguments(program, op.arguments, op.destinations) ~ ")", temps(program, op.arguments, op.destinations)) }}''')
t = edit(t, '''arguments(program, op.destinations + op.captures, op.destinations, binders.names) ~ ")") }}''',
            '''arguments(program, op.destinations + op.captures, op.destinations, binders.names) ~ ")", temps(program, op.destinations + op.captures, op.destinations)) }}''')
# A map writes one array element per point: through a local, then into place.
t = edit(t, '''{{ status(region_name ~ "_map(cf" ~ arguments(program, op.captures, [], binders.names) ~ ", " ~ dst ~ " + point * " ~ element.scalar_count ~ "u)") }}''',
'''var e_v: {{ atype(element) }};
{{ status(region_name ~ "_map(cf" ~ arguments(program, op.captures, [], binders.names) ~ ", &e_v)") }}
for (var k = 0u; k < {{ element.scalar_count }}u; k++) { (*{{ dst }})[point * {{ element.scalar_count }}u + k] = e_v[k]; }''')
t = edit(t, '''{% if is_array(slot.value_type) %}s{{ slot.id }}: u32{% else %}p{{ slot.id }}''',
            '''{% if is_array(slot.value_type) %}s{{ slot.id }}: ptr<function, {{ atype(slot.value_type) }}>{% else %}p{{ slot.id }}''')
t = edit(t, '''{% if is_array(slot.value_type) %}o{{ slot.id }}: u32{% else %}o{{ slot.id }}: ptr''',
            '''{% if is_array(slot.value_type) %}o{{ slot.id }}: ptr<function, {{ atype(slot.value_type) }}>{% else %}o{{ slot.id }}: ptr''')
t = edit(t, '''let s{{ slot.id }} = fb + {{ cell(frame.slots[loop.index0], cell_bytes) }}u;''',
            '''var s{{ slot.id }}_v: {{ atype(slot.value_type) }}; let s{{ slot.id }} = &s{{ slot.id }}_v;''')
t = edit(t, '''let r{{ loop.index0 }} = fb + {{ cell(cells, cell_bytes) }}u;''',
            '''var r{{ loop.index0 }}_v: {{ atype(ty) }}; let r{{ loop.index0 }} = &r{{ loop.index0 }}_v;''')
# A scalar result needs no loop. Drivers fold a one-iteration loop, but a host
# that guards every loop against non-termination pays for each one.
unit = "for (var k = 0u; k < {{ ty.scalar_count }}u; k++) {"
if t.count(unit) < 4:
    sys.exit("patch_locals: the per-element loop header changed upstream")
t = t.replace(unit, "{% if ty.scalar_count == 1 %}{ let k = 0u;{% else %}" + unit + " {% endif %}")
# No shared workspace, so no accessors.
for accessor in ['''fn rmc_ldf(i: u32) -> f32 { return bitcast<f32>(rmc_work[i]); }
''', '''fn rmc_stf(i: u32, v: f32) { rmc_work[i] = bitcast<u32>(v); }
''', '''fn rmc_ldi(i: u32) -> i32 { return bitcast<i32>(rmc_work[i]); }
''', '''fn rmc_sti(i: u32, v: i32) { rmc_work[i] = bitcast<u32>(v); }
''', '''fn rmc_ldb(i: u32) -> bool { return rmc_work[i] != 0u; }
''', '''fn rmc_stb(i: u32, v: bool) { rmc_work[i] = select(0u, 1u, v); }
''']:
    t = edit(t, accessor, "")
code = re.sub(r"\{#.*?#\}", "", t, flags=re.S)
if re.search(r"rmc_work|rmc_ld|rmc_st", code):
    sys.exit("patch_locals: the typed-function printer still refers to the shared workspace")
path.write_text(t)

# ---- kernel.wgsl.jinja: argument staging of a call from the refresh ---------
path = target / "kernel.wgsl.jinja"
k = path.read_text()
# A directory target cannot publish a shared partial, so the printer's macros
# are placed in the same template by make-wgsl-pixel.sh and need no import.
k = edit(k, '''{%- from "wgsl-typed-functions.jinja" import functions as typed_functions, tag, workspace_binding, wtype %}\n''', '')
k = edit(k, '''{%- set input_base = staging.inputs[loop.index0] %}
{%- for k in range(ty.scalar_count) %}
            rmc_st{{ tag(ty) }}(work_base + {{ input_base + k }}u, {{ import_scalar(ty, "lr" ~ (start + k)) }});
{%- endfor %}''',
'''{%- set argument = loop.index0 %}
            var lai{{ argument }}: {{ atype(ty) }};
{%- for k in range(ty.scalar_count) %}
            lai{{ argument }}[{{ k }}] = {{ import_scalar(ty, "lr" ~ (start + k)) }};
{%- endfor %}''')
k = edit(k, '''{%- if output.value_type.scalar_count <= 1 %}
            var lb{{ loop.index0 }}: {{ wtype(output.value_type) }};
{%- endif %}''',
'''{%- if output.value_type.scalar_count <= 1 %}
            var lb{{ loop.index0 }}: {{ wtype(output.value_type) }};
{%- else %}
            var lao{{ loop.index0 }}: {{ atype(output.value_type) }};
{%- endif %}''')
k = edit(k, '''{% if ty.scalar_count > 1 %}work_base + {{ staging.inputs[loop.index0] }}u{% else %}la{{ loop.index0 }}{% endif %}''',
            '''{% if ty.scalar_count > 1 %}&lai{{ loop.index0 }}{% else %}la{{ loop.index0 }}{% endif %}''')
k = edit(k, '''{% if output.value_type.scalar_count > 1 %}work_base + {{ staging.outputs[loop.index0] }}u{% else %}&lb{{ loop.index0 }}{% endif %}''',
            '''{% if output.value_type.scalar_count > 1 %}&lao{{ loop.index0 }}{% else %}&lb{{ loop.index0 }}{% endif %}''')
k = edit(k, '''{%- set output_base = staging.outputs[loop.index0] %}
{%- for k in range(ty.scalar_count) %}
                lr{{ cursor.value + k }} = {{ export_scalar(ty, "rmc_ld" ~ tag(ty) ~ "(work_base + " ~ (output_base + k) ~ "u)") }};''',
'''{%- set result = loop.index0 %}
{%- for k in range(ty.scalar_count) %}
                lr{{ cursor.value + k }} = {{ export_scalar(ty, "lao" ~ result ~ "[" ~ k ~ "]") }};''')
path.write_text(k)
print("patch_locals: array values are function-local")
