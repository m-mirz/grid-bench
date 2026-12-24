"""triplets: CIM RDF/XML as one long table of (ID, KEY, VALUE, INSTANCE_ID)
triples, on polars, with CIM/XML export and SHACL validation.

Installed as `triplets[polars,sparql,oxigraph]`: triplets picks its engines
by what is installed (parser, export, SPARQL, validation alike), and these
are the extras its docs name for speed. Without `oxigraph`, the shapes'
`sh:sparql` constraints run on rdflib: with triplets 0.2.0, Svedala's
validation took 430 s instead of 4 s, and found 10 more violations (17,361
against 17,351), a difference between triplets' own engines, left as it is.

- import: `polars.read_RDF` on the case's files (the polars engine, as in
  cim-bench).
- export: `export_to_cimxml` with the CGMES 3.0 export schema
  (`ENTSOE_CGMES_3_0_0_552_ED1`), one XML file per input instance
  (`XML_PER_INSTANCE`, no zip), to memory, then written into the output
  directory. Written to memory because triplets names the files it
  writes after their absolute source paths, so `export_base_path` is
  dropped by `os.path.join` and it writes over the source files.
- validate: `read_RDF` on the files, then `.validation.shacl.validate` against
  the ENTSO-E CGMES 3.0 shapes for these profiles (`cases.registry.CIM_SHAPES`;
  triplets ships no rules of its own) with the same export schema as
  `rdf_map`, and `rdf_map_scope="*"`: every profile of that schema, since the
  files hold several (EQ with operation and short circuit data, SSH, TP, SV)
  and are checked as one model. Default engine: polars, with `sh:sparql`
  constraints and SPARQL targets on oxigraph. triplets compiles shapes once
  per process, keyed by content: the untimed warm-up compiles them and the
  timed rounds reuse them, as a user validating several models does. The
  polars engine skips what it cannot express (some `sh:path` forms,
  `sh:nodeKind sh:BlankNode`; it says so in warnings); `engine="pyshacl"`
  would cover them, at rdflib's speed.
  The type of an object that is in EQ and in SSH is checked once; triplets
  0.2.0 checked it once per file, so its counts are higher.
- Not done: no `lexical=False`, no `context` enrichment of the report.
"""
from collections import Counter
from pathlib import Path

from adapters.cim_adapter import CimAdapter
from cases.registry import CIM_SHAPES, cim_files


class TripletsCim(CimAdapter):
    name = "triplets"
    display_name = "triplets"
    color = "#2a78d8"   # tools/palette.py: Python blue, base, dashed
    package = "triplets"
    modules = ("polars", "triplets", "triplets.export", "triplets.export_schema", "triplets.validation")
    language = "python"
    validates = True
    settings = {"engine": "polars (+ oxigraph for SPARQL)", "export_schema": "ENTSOE_CGMES_3_0_0_552_ED1",
                "export_type": "XML_PER_INSTANCE", "rules": "ENTSO-E CGMES 3.0 SHACL (CIM_SHAPES)"}

    def load(self, case):
        import polars
        import triplets  # noqa: F401 - registers read_RDF and the accessors on polars
        return polars.read_RDF([str(p) for p in cim_files(case)])

    def export(self, model, out_dir):
        from triplets.export import ExportType, export_to_cimxml
        from triplets.export_schema import schemas
        for f in export_to_cimxml(model, rdf_map=schemas.ENTSOE_CGMES_3_0_0_552_ED1,
                                  export_type=ExportType.XML_PER_INSTANCE, export_to_memory=True):
            f.seek(0)
            (Path(out_dir) / Path(f.name).name).write_bytes(f.read())

    def validate(self, case):
        from triplets.export_schema import schemas
        # an empty glob would validate against nothing, silently
        assert CIM_SHAPES, "no SHACL shapes: is data/application-profiles-library checked out?"
        found = self.load(case).validation.shacl.validate(
            [str(p) for p in CIM_SHAPES], rdf_map=schemas.ENTSOE_CGMES_3_0_0_552_ED1, rdf_map_scope="*")
        return {"violations": len(found), "by_severity": dict(Counter(found["SEVERITY"]))}

    def counts(self, model):
        def n(cls):
            table = model.type_tableview(cls, string_to_number=False)
            return 0 if table is None else len(table)
        return {"read": len(model), "unit": "triples", "lines": n("ACLineSegment"), "generators": n("SynchronousMachine"),
                "loads": sum(n(c) for c in ("ConformLoad", "NonConformLoad", "EnergyConsumer")),
                "substations": n("Substation")}
