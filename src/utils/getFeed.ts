import rss from "@astrojs/rss";
import { getCollection } from "astro:content";
import { getRelativeLocaleUrl } from "astro:i18n";
import { getSortedPosts } from "@/utils/getSortedPosts";
import { getPostUrl } from "@/utils/getPostPaths";
import config from "@/config";

/** The RSS feed of one language: its projects and study notes, newest first. */
export async function getFeed(lang: "en" | "ko") {
  const inLanguage = ({ data, id }: { data: { draft: boolean }; id: string }) =>
    !data.draft && id.startsWith(`${lang}/`);
  const projects = await getCollection("projects", inLanguage);
  const studies = await getCollection("study", inLanguage);

  const items = [...projects, ...studies].map(({ collection, data, id }) => ({
    link: getRelativeLocaleUrl(
      lang,
      `${collection}/${id.slice(lang.length + 1)}`
    ),
    title: data.title,
    description: data.description,
    pubDate: data.pubDatetime,
  }));

  // The posts collection has no folders for languages.
  if (lang === config.site.lang) {
    for (const { data, id, filePath } of getSortedPosts(
      await getCollection("posts")
    ))
      items.push({
        link: getPostUrl(id, filePath, lang),
        title: data.title,
        description: data.description,
        pubDate: data.pubDatetime,
      });
  }

  return rss({
    title: config.site.title,
    description: config.site.description,
    site: config.site.url,
    items: items.sort((a, b) => b.pubDate.getTime() - a.pubDate.getTime()),
  });
}
