import type { Metadata } from "next";
import Link from "next/link";
import { notFound } from "next/navigation";
import sanitizeHtml from "sanitize-html";
import { findArticle, publishedOn } from "@/lib/cms";

export const dynamic = "force-dynamic";

type Props = { params: Promise<{ slug: string }> };

export async function generateMetadata({ params }: Props): Promise<Metadata> {
  const article = (await findArticle((await params).slug))?.[0];
  return article ? { title: article.title, description: article.excerpt ?? undefined } : {};
}

export default async function ArticlePage({ params }: Props) {
  const found = await findArticle((await params).slug);
  if (found === null) throw new Error("The content server is not reachable.");
  const article = found[0];
  if (!article) notFound();

  // The import already cleans the HTML. It is cleaned again here because editors can change it in Strapi.
  const body = sanitizeHtml(article.body ?? "", {
    allowedTags: sanitizeHtml.defaults.allowedTags.concat(["img"]),
    allowedAttributes: { a: ["href", "title"], img: ["src", "alt", "width", "height"] },
  });

  return (
    <main className="min-h-screen bg-slate-900 px-4 py-8">
      <article className="mx-auto max-w-3xl break-words text-slate-200">
        <nav aria-label="Breadcrumb">
          <Link href="/articles" className="text-sky-300 hover:underline">
            All articles
          </Link>
        </nav>
        <h1 className="mt-4 text-3xl font-bold text-white">{article.title}</h1>
        {article.wpPublishedAt && (
          <p className="mt-2 text-sm text-slate-400">
            <time dateTime={article.wpPublishedAt}>{publishedOn(article.wpPublishedAt)}</time>
          </p>
        )}
        <div
          className="mt-6 space-y-4 [&_a]:text-sky-300 [&_img]:max-w-full [&_li]:ml-6 [&_ol]:list-decimal [&_ul]:list-disc"
          dangerouslySetInnerHTML={{ __html: body }}
        />
      </article>
    </main>
  );
}
