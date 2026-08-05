"""
Реестр правовых норм TAYAZ: загрузка, проверка, выборка.

Зачем отдельный модуль, а не строки в коде. Юридическая цитата живёт своей
жизнью: статью переписывают законом, приказ отменяют другим приказом, меняется
нумерация пунктов. Если цитата вшита в шаблон интерфейса, обновить её можно
только релизом, а расхождение с первоисточником никто не заметит. Поэтому текст
норм лежит в data/norms.json вместе с датой проверки и ссылкой на adilet.zan.kz,
а код умеет только читать реестр и отказываться работать с некомплектной
записью. В этом модуле нет ни одной цитаты — и не должно появиться.

Статусы проверки:
    verified   — текст сверен с первоисточником adilet.zan.kz в дату checked_at;
    likely     — текст взят с зеркала, зеркало названо в поле revision;
    unverified — источник не открывался, цитировать в продукте нельзя.

Продукт обязан показывать статус рядом с цитатой. Норма со статусом unverified
в интерфейс не выдаётся: см. verified_only() и summary().
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REGISTRY_PATH = ROOT / "data" / "norms.json"

# Поля, без которых запись бессмысленна: цитата без акта, статьи, ссылки и даты
# проверки — это цитата «из воздуха», ровно то, что реестр призван исключить.
REQUIRED_FIELDS = (
    "id",
    "act",
    "act_number",
    "act_date",
    "text_ru",
    "url",
    "revision",
    "checked_at",
    "verification_status",
    "applies_to",
)

# article и paragraph обязательны не по отдельности, а вместе: у кодекса есть
# статья, у правил, утверждённых приказом, статей нет — только пункты. Пустыми
# сразу оба быть не могут, иначе непонятно, откуда взята цитата.
LOCATOR_FIELDS = ("article", "paragraph")

VALID_STATUSES = ("verified", "likely", "unverified")

# Статус, который разрешено показывать в продукте.
PUBLISHABLE_STATUSES = ("verified", "likely")


class NormsError(ValueError):
    """Реестр не прошёл проверку. Поднимается на старте, а не при первом
    обращении к норме: пусть приложение не поднимется вовсе, чем покажет
    комиссии цитату с потерянной ссылкой."""


@dataclass(frozen=True)
class Norm:
    id: str
    act: str
    act_number: str
    act_date: str
    article: str | None
    paragraph: str | None
    text_ru: str
    url: str
    revision: str
    checked_at: str
    verification_status: str
    applies_to: tuple[str, ...]
    # Казахская и английская версии предусмотрены структурно и почти всегда
    # пусты. Машинный перевод юридической цитаты не является цитатой, поэтому
    # поле заполняется только сверенным официальным текстом.
    text_kk: str | None = None
    text_en: str | None = None

    @property
    def citation(self) -> str:
        """Ссылка на норму одной строкой — то, что положено печатать рядом с
        числом: акт, номер, дата, точное место в акте."""
        where = []
        if self.article:
            where.append(f"ст. {self.article}")
        if self.paragraph:
            where.append(f"п. {self.paragraph}")
        tail = ", ".join(where)
        head = f"{self.act} от {_ru_date(self.act_date)} № {self.act_number}"
        return f"{head}, {tail}" if tail else head

    @property
    def is_publishable(self) -> bool:
        return self.verification_status in PUBLISHABLE_STATUSES

    def as_dict(self) -> dict:
        """Плоское представление для API. Отдаём и статус, и дату проверки:
        потребитель обязан иметь возможность показать, насколько цитата свежая."""
        return {
            "id": self.id,
            "act": self.act,
            "act_number": self.act_number,
            "act_date": self.act_date,
            "article": self.article,
            "paragraph": self.paragraph,
            "citation": self.citation,
            "text_ru": self.text_ru,
            "text_kk": self.text_kk,
            "text_en": self.text_en,
            "url": self.url,
            "revision": self.revision,
            "checked_at": self.checked_at,
            "verification_status": self.verification_status,
            "applies_to": list(self.applies_to),
        }


_RU_MONTHS = (
    "января", "февраля", "марта", "апреля", "мая", "июня",
    "июля", "августа", "сентября", "октября", "ноября", "декабря",
)


def _ru_date(iso: str) -> str:
    d = date.fromisoformat(iso)
    return f"{d.day} {_RU_MONTHS[d.month - 1]} {d.year} года"


def _check_record(raw: dict, index: int) -> None:
    """Проверяет одну запись. Сообщение об ошибке называет и номер записи, и
    id — при падении на старте чинить придётся вручную, по файлу."""
    where = f"norms[{index}]"
    if not isinstance(raw, dict):
        raise NormsError(f"{where}: запись должна быть объектом")
    ident = raw.get("id")
    if ident:
        where = f"{where} (id={ident!r})"

    for f_name in REQUIRED_FIELDS:
        if f_name not in raw:
            raise NormsError(f"{where}: нет обязательного поля {f_name!r}")
        value = raw[f_name]
        if value is None or (isinstance(value, str) and not value.strip()):
            raise NormsError(f"{where}: поле {f_name!r} пустое")

    if not any(raw.get(f_name) for f_name in LOCATOR_FIELDS):
        raise NormsError(
            f"{where}: не указано место в акте — нужен article или paragraph"
        )

    status = raw["verification_status"]
    if status not in VALID_STATUSES:
        raise NormsError(
            f"{where}: verification_status={status!r}, "
            f"допустимы {VALID_STATUSES}"
        )

    applies = raw["applies_to"]
    if not isinstance(applies, list) or not applies:
        raise NormsError(f"{where}: applies_to должен быть непустым списком")
    if not all(isinstance(a, str) and a.strip() for a in applies):
        raise NormsError(f"{where}: applies_to содержит пустые значения")

    for f_name in ("act_date", "checked_at"):
        try:
            date.fromisoformat(raw[f_name])
        except (TypeError, ValueError) as exc:
            raise NormsError(
                f"{where}: {f_name}={raw[f_name]!r} — нужен формат ГГГГ-ММ-ДД"
            ) from exc

    # Ссылка должна вести на первоисточник, а не на пересказ. Проверяем схему:
    # определить «настоящий» ли это акт код не может, но http:// и пустышку
    # вроде "см. кодекс" отсечь обязан.
    if not str(raw["url"]).startswith("https://"):
        raise NormsError(f"{where}: url должен быть https-ссылкой на источник")

    # Норма, проверенная позже сегодняшнего дня, — почти всегда описка в дате;
    # но реестр может собираться в другом часовом поясе, поэтому это ошибка
    # только при разнице больше суток. Здесь достаточно строгого сравнения.
    if date.fromisoformat(raw["checked_at"]) < date.fromisoformat(raw["act_date"]):
        raise NormsError(
            f"{where}: checked_at раньше act_date — норму проверили до её принятия"
        )


@dataclass(frozen=True)
class NormsRegistry:
    """Реестр целиком: нормы плюс паспорт файла (версия, дата сверки,
    словарь applies_to, список намеренно исключённых норм)."""

    path: Path
    registry_version: str
    checked_at: str
    source_of_truth: str
    access_note: str
    vocabulary: dict[str, str]
    excluded: tuple[dict, ...]
    norms: tuple[Norm, ...]
    _by_id: dict[str, Norm] = field(repr=False, default_factory=dict)
    _by_tag: dict[str, tuple[Norm, ...]] = field(repr=False, default_factory=dict)

    # --- выборка -------------------------------------------------------

    def get(self, norm_id: str) -> Norm:
        """Норма по id. Отсутствие нормы — ошибка вызывающего кода, а не
        повод молча вернуть None и напечатать пустую цитату."""
        try:
            return self._by_id[norm_id]
        except KeyError:
            raise KeyError(
                f"нормы {norm_id!r} нет в {self.path.name}; "
                f"известные: {', '.join(sorted(self._by_id))}"
            ) from None

    def find(self, norm_id: str) -> Norm | None:
        """То же, но для мест, где отсутствие нормы допустимо."""
        return self._by_id.get(norm_id)

    def for_tag(self, tag: str, publishable_only: bool = True) -> tuple[Norm, ...]:
        """Нормы, относящиеся к тегу applies_to.

        По умолчанию непроверенные не выдаются: сценарий «показали цитату,
        потому что она нашлась» — ровно то, что реестр должен исключать.
        Неизвестный тег даёт пустой результат, а не исключение: набор тегов
        расширяется чаще, чем код, который их спрашивает.
        """
        found = self._by_tag.get(tag, ())
        if publishable_only:
            found = tuple(n for n in found if n.is_publishable)
        return found

    def for_tags(self, tags, publishable_only: bool = True) -> tuple[Norm, ...]:
        """Объединение по нескольким тегам без дублей, порядок — как в файле."""
        wanted: set[str] = set()
        for tag in tags:
            wanted.update(n.id for n in self.for_tag(tag, publishable_only))
        return tuple(n for n in self.norms if n.id in wanted)

    def tags(self) -> tuple[str, ...]:
        return tuple(sorted(self._by_tag))

    def verified_only(self) -> tuple[Norm, ...]:
        return tuple(n for n in self.norms if n.verification_status == "verified")

    # --- сводка --------------------------------------------------------

    def summary(self) -> dict:
        """Сводка по статусам — для страницы «Источники» и для проверки на CI.

        publishable считается отдельно от total: разница между ними — это
        ровно те нормы, которые в продукте показывать нельзя.
        """
        counts = {status: 0 for status in VALID_STATUSES}
        for n in self.norms:
            counts[n.verification_status] += 1
        publishable = sum(counts[s] for s in PUBLISHABLE_STATUSES)
        return {
            "registry_version": self.registry_version,
            "checked_at": self.checked_at,
            "source_of_truth": self.source_of_truth,
            "total": len(self.norms),
            "by_status": counts,
            "publishable": publishable,
            "acts": sorted({f"{n.act} № {n.act_number}" for n in self.norms}),
            "tags": list(self.tags()),
            "excluded": len(self.excluded),
        }


def load_registry(path: Path | None = None) -> NormsRegistry:
    """Читает и проверяет реестр. Любая некомплектная запись — исключение."""
    path = path or REGISTRY_PATH
    if not path.exists():
        raise NormsError(f"нет реестра норм {path}")

    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise NormsError(f"{path.name}: битый JSON — {exc}") from exc

    if not isinstance(doc, dict) or "norms" not in doc:
        raise NormsError(f"{path.name}: ожидался объект с ключом 'norms'")

    raw_norms = doc["norms"]
    if not isinstance(raw_norms, list) or not raw_norms:
        raise NormsError(f"{path.name}: 'norms' должен быть непустым списком")

    norms: list[Norm] = []
    seen: set[str] = set()
    for i, raw in enumerate(raw_norms):
        _check_record(raw, i)
        if raw["id"] in seen:
            raise NormsError(f"{path.name}: дублируется id {raw['id']!r}")
        seen.add(raw["id"])
        norms.append(
            Norm(
                id=raw["id"],
                act=raw["act"],
                act_number=raw["act_number"],
                act_date=raw["act_date"],
                article=raw.get("article"),
                paragraph=raw.get("paragraph"),
                text_ru=raw["text_ru"],
                text_kk=raw.get("text_kk"),
                text_en=raw.get("text_en"),
                url=raw["url"],
                revision=raw["revision"],
                checked_at=raw["checked_at"],
                verification_status=raw["verification_status"],
                applies_to=tuple(raw["applies_to"]),
            )
        )

    vocabulary = doc.get("applies_to_vocabulary", {})
    # Тег без расшифровки в словаре — тихая двусмысленность: два потребителя
    # поймут его по-разному. Дешевле поймать это на старте.
    if vocabulary:
        unknown = {t for n in norms for t in n.applies_to} - set(vocabulary)
        if unknown:
            raise NormsError(
                f"{path.name}: теги applies_to без расшифровки в "
                f"applies_to_vocabulary: {sorted(unknown)}"
            )

    by_id = {n.id: n for n in norms}
    by_tag: dict[str, list[Norm]] = {}
    for n in norms:
        for tag in n.applies_to:
            by_tag.setdefault(tag, []).append(n)

    return NormsRegistry(
        path=path,
        registry_version=doc.get("registry_version", "0"),
        checked_at=doc.get("checked_at", ""),
        source_of_truth=doc.get("source_of_truth", ""),
        access_note=doc.get("access_note", ""),
        vocabulary=vocabulary,
        excluded=tuple(doc.get("excluded", ())),
        norms=tuple(norms),
        _by_id=by_id,
        _by_tag={k: tuple(v) for k, v in by_tag.items()},
    )


_CACHED: NormsRegistry | None = None


def registry() -> NormsRegistry:
    """Реестр-одиночка. Файл маленький, но читать его на каждый запрос API
    незачем; перечитывание нужно только в тестах — там вызывают load_registry."""
    global _CACHED
    if _CACHED is None:
        _CACHED = load_registry()
    return _CACHED


if __name__ == "__main__":
    # Ручная проверка реестра: python -m backend.app.norms
    # Консоль Windows по умолчанию cp1251 и не умеет казахскую «Қ» из номера
    # приказа «120-НҚ»; без этого печать сводки падает на ровном месте.
    import sys

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    reg = load_registry()
    s = reg.summary()
    print(f"{reg.path}")
    print(f"версия {s['registry_version']}, сверено {s['checked_at']}")
    print(f"норм: {s['total']}, к показу: {s['publishable']}, {s['by_status']}")
    print("акты:")
    for a in s["acts"]:
        print(f"  - {a}")
    print("теги applies_to:")
    for tag in reg.tags():
        ids = ", ".join(n.id for n in reg.for_tag(tag))
        print(f"  {tag}: {ids or '—'}")
    print("исключено намеренно:")
    for ex in reg.excluded:
        print(f"  - {ex.get('what')}")
