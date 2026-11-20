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
    { media: "(prefers-color-scheme: light)", color: "#f6f4ef" },
    { media: "(prefers-color-scheme: dark)", color: "#171614" },
  ],
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="ar" dir="rtl" className={`${plex.variable} ${plexArabic.variable} h-full antialiased`}>
      <body className="min-h-full">{children}</body>
    </html>
  );
}
