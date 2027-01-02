"""A complete canonical ICGEM tide constituent exchange model."""

from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path

from ._coefficient_stream import _CONTENT_LIMIT, _SOURCE_LIMIT
from ._constituent_output import _encode_ocean_tides
from ._model_destination import _resolve_destination
from ._model_output import _publish_output
from ._record_index import _record_index
from ._tide_consistency import _tide_consistency
from ._tide_roundtrip import _period_value, _phase_period, _tide_roundtrip

_LINE_LIMIT = 65536
_INDEX_LIMIT = 32 * 1024**2


def _read_rows(index):
    """Accept whitespace variations but never silently discard source data."""
    declarations = []
    records = []
    begun = ended = False
    for ordinal in range(len(index)):
        raw = index.line(ordinal).raw
        if any(byte not in (9, 10, 13) and not 32 <= byte <= 126 for byte in raw):
            raise ValueError("Unsupported non-printable tide text")
        row = tuple(raw.decode("ascii").split())
        if not row:
            continue
        if row[0] == "begin_of_head":
            if begun or ended or declarations or len(row) != 1:
                raise ValueError("Unexpected tide header start")
            begun = True
        elif row[0] == "end_of_head":
            if ended or len(row) != 1:
                raise ValueError("Unexpected tide header end")
            ended = True
        elif ended:
            records.append(row)
        else:
            declarations.append(row)
    if not ended:
        raise ValueError("Missing tide header end")
    return tuple(declarations), tuple(records)


class _Discard:
    def write(self, data):
        return len(data)


@dataclass(frozen=True, slots=True, kw_only=True)
class OceanTideModel:
    """Represent a tide product, preserving CS and AP families independently.

    Parameters
    ----------
    declarations : iterable of sequences of str
        Header keyword and value tokens, without header delimiters.
    records : iterable of sequences of str
        Love numbers and individual cosine/sine or amplitude/phase records.
        Each row includes the record keyword and its exact numeric tokens.
    amplitude_unit : str
        Declared unit of the amplitude values.
    phase_unit : str
        Angular unit for the phase values.
    phase_cycle : str
        Positive decimal spelling of one turn in the declared phase unit.

    Notes
    -----
    The constructor validates the full product
    and stores immutable tuples in canonical order, retaining all numeric and
    identifier lexemes. No amplitude/phase conversion, astronomical frequency
    inference, normalisation change, or load correction is performed.

    The amplitude and phase unit declarations and a decimal phase cycle are
    mandatory caller evidence; ICGEM tide text does not encode these units.
    Optional density and normalisation omissions are exposed as None, not
    defaulted into new declarations. Sparse Love-number degrees remain sparse.
    Physical load-readiness is a separate check with explicit load families.

    The header and channel properties return detached dictionaries. Source
    identity, when read from a file, is the original (container SHA-256,
    selected content SHA-256, member), and does not participate in equality.

    Examples
    --------
    >>> from pathlib import Path
    >>> from tempfile import TemporaryDirectory
    >>> from pygeoid.io import OceanTideModel
    >>> model = OceanTideModel(
    ...     declarations=[s.split() for s in (
    ...         "product_type ocean_tides", "modelname Tide", "max_degree 1",
    ...         "earth_gravity_constant 4e14", "radius 6e6", "errors no",
    ...         "water_density 1030")],
    ...     records=[s.split() for s in (
    ...         "lovnr 1 -0.2", "ocs 1 1 pro +001.234 1 2",
    ...         "oap 1 1 pro +001.234 3 90")],
    ...     amplitude_unit="m", phase_unit="degree", phase_cycle="360")
    >>> with TemporaryDirectory() as tmp:
    ...     path = Path(tmp) / "tide.gfc"
    ...     model.to_file(path)
    ...     again = OceanTideModel.from_file(path, amplitude_unit="m",
    ...         phase_unit="degree", phase_cycle="360")
    >>> model == again
    True
    >>> again.love_numbers
    {1: -0.2}
    """

    declarations: tuple[tuple[str, ...], ...]
    records: tuple[tuple[str, ...], ...]
    amplitude_unit: str
    phase_unit: str
    phase_cycle: str
    source: tuple[str, str, str | None] | None = field(
        default=None, compare=False, init=False
    )

    def __post_init__(self):
        if (
            not isinstance(self.amplitude_unit, str)
            or not self.amplitude_unit.strip()
            or not self.amplitude_unit.isprintable()
        ):
            raise ValueError("Missing or invalid amplitude unit declaration")
        cycle = _period_value(self.phase_cycle)
        if cycle <= 0:
            raise ValueError("Expected positive phase cycle")
        _phase_period(self.phase_unit, cycle)
        # Canonicalise with the existing writer, including its exact token
        # validation and deterministic header/body ordering. Materialise a
        # detached immutable model even if the caller passed generators.
        stream = BytesIO()
        _encode_ocean_tides(self.declarations, self.records, stream, order="canonical")
        rows = tuple(
            tuple(line.decode("ascii").split())
            for line in stream.getvalue().splitlines()
        )
        boundary = rows.index(("end_of_head",))
        object.__setattr__(self, "declarations", rows[1:boundary])
        object.__setattr__(self, "records", rows[boundary + 1 :])

    def _product(self):
        return _tide_consistency(
            self.declarations,
            self.records,
            load_families=(),
            water_density=None,
            stream=_Discard(),
            order="canonical",
        )

    @property
    def header(self):
        """Declared/effective metadata, without inventing optional fields."""
        return self._product().header

    @property
    def name(self):
        """Return the declared tide model name."""
        return dict(self.declarations)["modelname"]

    @property
    def max_degree(self):
        """Return the declared maximum harmonic degree."""
        return self.header["degree"]

    @property
    def water_density(self):
        """Return the declared water density in kg/m³, or None if omitted."""
        return self.header["water_density"]

    @property
    def love_numbers(self):
        """Return dimensionless Love numbers keyed by their supplied degree."""
        return self.header["love"]

    @property
    def cs(self):
        """Separate CS records keyed by family, degree, order and identity."""
        return self._product().cs

    @property
    def amplitude_phase(self):
        """Separate AP records, retaining phases and uncertainty tokens."""
        return self._product().amplitude_phase

    @classmethod
    def from_file(
        cls,
        path,
        *,
        amplitude_unit,
        phase_unit,
        phase_cycle,
        member=None,
        source_limit=_SOURCE_LIMIT,
        content_limit=_CONTENT_LIMIT,
        line_limit=_LINE_LIMIT,
        index_limit=_INDEX_LIMIT,
    ):
        """Read a bounded local ICGEM tide file or one explicitly named member.

        Parameters
        ----------
        path : path-like
            Local ICGEM tide file or archive.
        amplitude_unit, phase_unit : str
            Caller-supplied amplitude and angular phase units.
        phase_cycle : str
            Decimal value of one turn in the supplied angular unit.
        member : str or None, optional
            Explicit ZIP member name, omitted for plain files.
        source_limit, content_limit : int, optional
            Maximum source and expanded content sizes in bytes, each
            2 GiB by default.
        line_limit, index_limit : int, optional
            Maximum line and record index sizes in bytes, respectively
            64 KiB and 32 MiB by default.

        Returns
        -------
        OceanTideModel
            Validated constituents with the selected source identity.

        Raises
        ------
        ValueError
            The declarations, records or units are invalid, the input
            exceeds a size limit or a comment cannot be preserved.
        """
        with _record_index(
            path,
            member=member,
            source_limit=source_limit,
            content_limit=content_limit,
            line_limit=line_limit,
            index_limit=index_limit,
        ) as index:
            declarations, records = _read_rows(index)
            result = cls(
                declarations=declarations,
                records=records,
                amplitude_unit=amplitude_unit,
                phase_unit=phase_unit,
                phase_cycle=phase_cycle,
            )
            object.__setattr__(
                result,
                "source",
                (index.source_digest, index.content_digest, index.member),
            )
        return result

    def to_file(
        self,
        path,
        *,
        format=None,
        overwrite=False,
        source_limit=_SOURCE_LIMIT,
        content_limit=_CONTENT_LIMIT,
        line_limit=_LINE_LIMIT,
        index_limit=_INDEX_LIMIT,
    ):
        """Publish one canonical text file only after independent read-back.

        Parameters
        ----------
        path : path-like
            Local output filename. ZIP output is unsupported.
        format : {'icgem'} or None, optional
            Infer ICGEM from ``.gfc`` by default or specify the format
            explicitly for another plain filename.
        overwrite : bool, optional
            Replace an existing file after verification. Default is False.
        source_limit, content_limit : int, optional
            Maximum source and expanded content sizes in bytes, each
            2 GiB by default.
        line_limit, index_limit : int, optional
            Maximum line and record index sizes in bytes, respectively
            64 KiB and 32 MiB by default.

        Raises
        ------
        FileExistsError
            The path exists and replacement was not requested.
        ValueError
            The destination is invalid or the staged file failed checks.

        Notes
        -----
        All original decimal tokens must survive, including phases of
        zero-amplitude rows. Supply unit metadata again when reading.
        """
        path = Path(path)
        _resolve_destination(path, format=format)

        def produce(stage):
            _encode_ocean_tides(
                self.declarations, self.records, stage, order="canonical"
            )
            stage.flush()
            with _record_index(
                stage.name,
                source_limit=source_limit,
                content_limit=content_limit,
                line_limit=line_limit,
                index_limit=index_limit,
            ) as index:
                checked = _tide_roundtrip(
                    self.declarations,
                    self.records,
                    index,
                    amplitude_unit=self.amplitude_unit,
                    phase_unit=self.phase_unit,
                    phase_cycle=self.phase_cycle,
                )
            inspected = checked.inspection
            located = list(inspected.header["love_records"])
            located.extend(
                (row["location"], row["raw"])
                for group in (inspected.cs, inspected.amplitude_phase)
                for row in group.values()
            )
            if (
                checked.changed_lexemes
                or tuple(inspected.header["declared"].items()) != self.declarations
                or tuple(row for _, row in sorted(located)) != self.records
            ):
                raise ValueError("Changed canonical tide records or order")

        _publish_output(path, produce, replace=overwrite)
