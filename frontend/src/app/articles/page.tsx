import type { Metadata } from "next";
import Link from "next/link";
import { listArticles, publishedOn } from "@/lib/cms";

export const dynamic = "force-dynamic";

export const metadata: Metadata = { title: "Articles" };

export default async function ArticlesPage() {
  const articles = await listArticles();

  return (
    <main className="min-h-screen bg-slate-900 px-4 py-8">
      <div className="mx-auto max-w-3xl">
        <nav aria-label="Breadcrumb">
          <Link href="/" className="text-sky-300 hover:underline">
            Knowledge base
          </Link>
        </nav>
        <h1 className="mt-4 mb-6 text-3xl font-bold text-white">Articles</h1>
        {articles === null && <p className="text-amber-300">The content server is not reachable.</p>}
        {articles?.length === 0 && <p className="text-slate-400">No articles yet.</p>}
        <ul className="space-y-4">
          {articles?.map((article) => (
            <li key={article.documentId} className="rounded-lg border border-slate-700 bg-slate-800 p-4">
              <h2 className="text-lg font-semibold">
                <Link href={`/articles/${article.slug}`} className="text-sky-300 hover:underline">
                  {article.title}
                </Link>
              </h2>
              {article.excerpt && <p className="mt-1 text-slate-300">{article.excerpt}</p>}
              {article.wpPublishedAt && (
                <p className="mt-2 text-sm text-slate-400">
                  <time dateTime={article.wpPublishedAt}>{publishedOn(article.wpPublishedAt)}</time>
                </p>
              )}
            </li>
          ))}
        </ul>
      </div>
    </main>
  );
}
