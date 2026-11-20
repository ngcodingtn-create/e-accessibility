import type { Metadata, Viewport } from "next";
import { IBM_Plex_Sans, IBM_Plex_Sans_Arabic } from "next/font/google";
import "./globals.css";

const plex = IBM_Plex_Sans({
  subsets: ["latin", "latin-ext"],
  variable: "--font-plex",
  display: "swap",
  // No metric-adjusted Arial stand-in: it would sit between the two families and take the Arabic letters.
  adjustFontFallback: false,
});

const plexArabic = IBM_Plex_Sans_Arabic({
  subsets: ["arabic"],
  weight: ["400", "500", "600"],
  variable: "--font-plex-arabic",
  display: "swap",
  // No metric-adjusted Arial stand-in: it would sit between the two families and take the Arabic letters.
  adjustFontFallback: false,
});

export const metadata: Metadata = {
  title: "Derja e-Access",
  description:
    "إسأل على الإجراءات الإدارية التونسية بالدارجة، والإجابة من المواقع الرسمية مع المصادر. — " +
    "Posez vos questions sur les démarches administratives tunisiennes ; les réponses viennent des pages officielles, avec leurs sources.",
};

export const viewport: Viewport = {
  width: "device-width",
  initialScale: 1,
  themeColor: [
    { media: "(prefers-color-scheme: light)", color: "#f7f6f3" },
    { media: "(prefers-color-scheme: dark)", color: "#111113" },
  ],
  colorScheme: "light dark",
};

// Applies a saved theme before the first paint, so a reader who picked one never sees the other flash.
const THEME_SCRIPT = `try{var t=localStorage.getItem("derja-e-access.theme");if(t==="light"||t==="dark")document.documentElement.dataset.theme=t}catch(e){}`;

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    // suppressHydrationWarning: the script above may set data-theme before React hydrates.
    <html lang="ar" dir="rtl" suppressHydrationWarning className={`${plex.variable} ${plexArabic.variable} h-full antialiased`}>
      <head>
        <script dangerouslySetInnerHTML={{ __html: THEME_SCRIPT }} />
      </head>
      <body className="h-full overflow-hidden">{children}</body>
    </html>
  );
}
