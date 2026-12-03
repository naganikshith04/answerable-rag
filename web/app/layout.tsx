import type { Metadata, Viewport } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "The Sieve: answerable RAG",
  description: "Answers with citations, and abstentions that are measured.",
};

export const viewport: Viewport = { width: "device-width", initialScale: 1, themeColor: "#04060D" };

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
