"use client";

import { Icon } from "./mark";

const SITES = [
  {
    key: "khadamet",
    name: "البوابة الوطنية للخدمات الإدارية",
    host: "khadamet.gov.tn",
    url: "https://khadamet.gov.tn/",
    what: "الخدمات الإدارية على الخط حسب الوزارة: الشروط، الوثائق، ورابط الخدمة.",
    how: "66 صفحة، مجموعة آليًا",
  },
  {
    key: "sicad",
    name: "SICAD",
    host: "sicad.gov.tn",
    url: "http://www.sicad.gov.tn/",
    what: "بطاقات الإجراءات الرسمية: جواز السفر، بطاقة التعريف، مضمون الولادة (عربي وفرنسي).",
    how: "6 صفحات",
  },
  {
    key: "interieur",
    name: "وزارة الداخلية",
    host: "services.interieur.gov.tn",
    url: "https://services.interieur.gov.tn/",
    what: "الإجراءات متاع بطاقة التعريف الوطنية وجواز السفر: أول مرة، تجديد، تغيير، ضياع.",
    how: "4 صفحات · CC BY 4.0",
  },
  {
    key: "iort",
    name: "الرائد الرسمي (المطبعة الرسمية)",
    host: "iort.gov.tn",
    url: "http://www.iort.gov.tn/WD120AWP/WD120Awp.exe/CONNECT/SITEIORT",
    what: "نصوص القوانين: تنقيح قانون جوازات السفر (2015، 2024) وقانون بطاقة التعريف (2024)، فصل بفصل.",
    how: "3 نصوص قانونية",
  },
];

export function SourcesView({ counts }: { counts: Record<string, number> | null }) {
  return (
    <div className="mx-auto w-full max-w-3xl px-4 pt-6 pb-16 sm:px-6">
      <h1 className="text-[1.35rem] font-medium tracking-tight text-ink">المصادر الرسمية</h1>
      <p className="mt-1.5 max-w-[60ch] text-[0.9rem] leading-7 text-muted">
        الإجابات تجي كان من نسخ محفوظة من المواقع هاذي، مع تاريخ الحفظ. كل جملة في الإجابة مربوطة بالمقطع اللي جات منه.
      </p>

      <ul className="mt-6 grid gap-3 sm:grid-cols-2">
        {SITES.map((s) => (
          <li key={s.key} className="flex flex-col rounded-2xl bg-panel p-4 ring-1 ring-line">
            <div className="flex items-start justify-between gap-3">
              <h2 className="text-[0.95rem] font-medium text-ink">{s.name}</h2>
              <span dir="ltr" className="shrink-0 rounded-full bg-panel-2 px-2 py-0.5 text-[0.7rem] text-ink-2 ring-1 ring-line-2 tabular-nums">
                {counts?.[s.key] ?? "…"} chunks
              </span>
            </div>
            <p className="mt-2 flex-1 text-[0.84rem] leading-6 text-muted">{s.what}</p>
            <div className="mt-3 flex items-center justify-between gap-2 text-[0.74rem] text-faint">
              <span>{s.how}</span>
              <a
                href={s.url}
                target="_blank"
                rel="noreferrer"
                dir="ltr"
                className="inline-flex items-center gap-1 text-ink-2 underline decoration-line-2 underline-offset-4 hover:text-ink hover:decoration-ink-2"
              >
                {s.host}
                <Icon name="link" size={12} />
              </a>
            </div>
          </li>
        ))}
      </ul>

      <div className="mt-4 rounded-2xl bg-panel p-4 ring-1 ring-line">
        <div className="flex items-start justify-between gap-3">
          <h2 className="text-[0.95rem] font-medium text-ink">Idaraty</h2>
          <span className="shrink-0 rounded-full bg-notice px-2 py-0.5 text-[0.7rem] text-notice-ink">موش مستعمل</span>
        </div>
        <p className="mt-2 text-[0.84rem] leading-6 text-muted">
          الموقع يمنع أدوات الذكاء الاصطناعي من نسخ محتواه، وشروطه تطلب إذن مسبق. الصفحات اللي تتحفظ باليد تنجم تتزاد.
        </p>
      </div>
    </div>
  );
}
