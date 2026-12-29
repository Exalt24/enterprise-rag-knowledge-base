/**
 * Server-side reads of the Strapi articles. CMS_URL is not exposed to the browser.
 */

const CMS_URL = process.env.CMS_URL || "http://127.0.0.1:1337";

export interface Article {
  documentId: string;
  title: string;
  slug: string;
  excerpt: string | null;
  body: string | null;
  wpPublishedAt: string | null;
}

async function read(path: string): Promise<Article[] | null> {
  try {
    const response = await fetch(`${CMS_URL}${path}`, { cache: "no-store" });
    if (!response.ok) return null;
    return (await response.json()).data as Article[];
  } catch {
    return null;
  }
}

export const publishedOn = (iso: string) =>
  new Intl.DateTimeFormat("en-GB", { dateStyle: "long", timeZone: "UTC" }).format(new Date(iso));

// null means the CMS could not be reached, which the page says out loud; [] means there are no articles.
export const listArticles = () => read("/api/articles?sort=wpPublishedAt:desc&pagination[pageSize]=100");

export const findArticle = (slug: string) =>
  read(`/api/articles?filters[slug][$eq]=${encodeURIComponent(slug)}`);
