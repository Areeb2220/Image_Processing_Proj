import type { Metadata } from "next";
import { JetBrains_Mono, Plus_Jakarta_Sans, Space_Grotesk } from "next/font/google";
import "./globals.css";
import { TopNavBar } from "@/components/TopNavBar";

const spaceGrotesk = Space_Grotesk({
  subsets: ["latin"],
  weight: ["500", "600", "700"],
  variable: "--font-space-grotesk",
  display: "swap",
});

const plusJakartaSans = Plus_Jakarta_Sans({
  subsets: ["latin"],
  weight: ["400", "500", "600", "700"],
  variable: "--font-plus-jakarta-sans",
  display: "swap",
});

const jetbrainsMono = JetBrains_Mono({
  subsets: ["latin"],
  weight: ["400", "500", "600"],
  variable: "--font-jetbrains-mono",
  display: "swap",
});

export const metadata: Metadata = {
  title: "R-SCAN AI — Precision Renal & Spinal Imaging Studio",
  description:
    "Dual-pipeline clinical imaging workstation uniting Kidney CT stone & tumor intelligence with Lumbar Spine MRI disc & stenosis grading inside an optical PACS lightbox.",
};

const themeInitScript = `
  try {
    var saved = localStorage.getItem('rscan-theme');
    if (saved === 'darkroom') {
      document.documentElement.setAttribute('data-theme', 'darkroom');
    }
  } catch (e) {}
`;

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html
      lang="en"
      className={`${spaceGrotesk.variable} ${plusJakartaSans.variable} ${jetbrainsMono.variable}`}
      suppressHydrationWarning
    >
      <head>
        <script dangerouslySetInnerHTML={{ __html: themeInitScript }} />
      </head>
      <body className="font-sans studio-canvas text-[var(--ink-primary)] min-h-screen flex flex-col">
        <TopNavBar />
        <main className="flex-1 w-full min-w-0">{children}</main>
      </body>
    </html>
  );
}
