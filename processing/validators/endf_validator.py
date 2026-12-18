from dataclasses import dataclass
from hashlib import file_digest
from importlib.metadata import PackageNotFoundError, version
from inspect import signature
from pathlib import Path
import logging

from processing.validators.tsl_temperature import validate_tsl_temperature as _validate_tsl_temperature


logger = logging.getLogger(__name__)


def make_endf_parser():
    """Create a full ENDF parser with control-record validation enabled.

    Returns
    -------
    EndfParserCpp or EndfParserPy
        A compiled parser when its control-record validation is available,
        otherwise the compatible Python parser. The fallback is selected only
        at construction; parsing failures must not be retried with another
        parser.
    """
    import endf_parserpy

    compiled = getattr(endf_parserpy, "EndfParserCpp", None)
    if compiled is not None:
        try:
            supports_validation = "validate_control_records" in signature(compiled).parameters
        except (TypeError, ValueError):
            supports_validation = False
        if supports_validation:
            try:
                parser = compiled(validate_control_records=True)
            except ImportError as exc:
                logger.debug("Compiled ENDF parser unavailable: %s", exc)
            else:
                logger.debug("Using EndfParserCpp with control-record validation")
                return parser

    logger.debug("Using EndfParserPy")
    return endf_parserpy.EndfParserPy()


@dataclass(frozen=True)
class _TslValidationReceipt:
    """Compact, picklable evidence from a successful full strict decode."""

    identity: tuple
    parser_policy: tuple
    mat: int | float
    natom: int | float
    ns: int | float
    lthr: int | float | None


class ValidatedTslPath(str):
    """String-compatible generated path carrying workflow-local validation evidence."""

    def __new__(cls, path, receipt=None):
        instance = super().__new__(cls, path)
        instance.receipt = receipt
        return instance


def _file_identity(path):
    """Fingerprint the actual bytes and detect replacement during the read."""
    try:
        path = Path(path).resolve(strict=True)
        with path.open("rb") as stream:
            before = path.stat()
            digest = file_digest(stream, "sha256").hexdigest()
            after = path.stat()
        def revision(stat):
            return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns
        if revision(before) == revision(after):
            return str(path), revision(after), digest
    except OSError:
        pass
    return None


def _parser_policy(parser):
    """Identify the factory's exact implementation and installed parser version."""
    cls = type(parser)
    try:
        return cls.__module__, cls.__qualname__, version("endf-parserpy")
    except PackageNotFoundError:
        return None


def _make_tsl_receipt(path, parser, tape, identity):
    # Reuse only a complete compact record. Invalid/incomplete metadata is
    # handled by the original ACE inference, with its own contextual errors.
    if identity is None or _file_identity(path) != identity:
        return None
    try:
        inelastic = tape[7][4]
        elastic = tape[7].get(2)
        mat, natom, ns = inelastic["MAT"], inelastic["B"][6], inelastic["NS"]
        lthr = elastic["LTHR"] if elastic is not None else None
        values = (mat, natom, ns) + ((lthr,) if elastic is not None else ())
        if not all(type(value) in (int, float) for value in values):
            return None
        policy = _parser_policy(parser)
        if policy is not None:
            return _TslValidationReceipt(identity, policy, mat, natom, ns, lthr)
        return None
    except (KeyError, TypeError, IndexError, ValueError):
        return None


def reusable_tsl_metadata(path, parser):
    """Recover compact raw fields only for an unmodified, validated tape.

    Ordinary paths, stale receipts and different parser policies return None.
    ACE inference still performs its existing field and composition validation.
    """
    if type(path) is not ValidatedTslPath or type(path.receipt) is not _TslValidationReceipt:
        return None
    receipt = path.receipt
    if receipt.parser_policy != _parser_policy(parser) or _file_identity(path) != receipt.identity:
        return None
    thermal = {4: {"MAT": receipt.mat, "B": {6: receipt.natom}, "NS": receipt.ns}}
    if receipt.lthr is not None:
        thermal[2] = {"LTHR": receipt.lthr}
    return {7: thermal}


class EndfValidator:
    """Validate ENDF thermal-scattering files after export or before processing."""

    @staticmethod
    def validate_tsl_temperature(
        file_path: str, requested_temperature: float, *, sample_id: str = "sample_000"
    ) -> tuple[float, ...]:
        """Validate ACE temperature against one representative MF7/MT4 tape.

        Parameters
        ----------
        file_path : str
            ENDF TSL evaluation to inspect.
        requested_temperature : float
            NJOY processing temperature in kelvin.
        sample_id : str, optional
            Sample identifier used for actionable diagnostics.

        Returns
        -------
        tuple of float
            Temperatures encoded in the TSL evaluation.
        """
        return _validate_tsl_temperature(
            file_path, requested_temperature, sample_id=sample_id
        )

    def __init__(self, *, retain_metadata: bool = False):
        """Initialize the parser and optionally retain compact validation evidence."""
        self.parser = make_endf_parser()
        self.retain_metadata = retain_metadata
        self.validated_path = None

    def validate_sab_tape(self, file_path: str) -> bool:
        """
        Check an ENDF file for the MF7/MT4 thermal-inelastic section.

        The parser returns a single-material dictionary keyed first by MF and
        then by MT. This check verifies section presence after parsing, not
        the physical consistency of the thermal-scattering data.

        Parameters
        ----------
        file_path : str
            Path to the ENDF file to validate.

        Returns
        -------
        bool
            ``True`` if the file is nonempty, can be parsed, and contains
            MF7/MT4; ``False`` otherwise.
        """
        self.validated_path = None
        path = Path(file_path)
        if not path.is_file() or path.stat().st_size == 0:
            return False

        try:
            identity = _file_identity(path) if self.retain_metadata else None
            # Parse the tape into a Python dictionary structure
            tape_data = self.parser.parsefile(str(path))

            # For a single-material file, parsefile() maps MF numbers directly
            # to dictionaries of MT sections (there is no outer MAT level).
            valid = 7 in tape_data and 4 in tape_data[7]
            if valid and self.retain_metadata:
                receipt = _make_tsl_receipt(path, self.parser, tape_data, identity)
                if receipt is not None:
                    self.validated_path = ValidatedTslPath(str(file_path), receipt)
            return valid

        except Exception:
            # If endf_parserpy throws ANY parsing error (corrupted file, missing headers),
            # it is strictly not a valid tape.
            return False
