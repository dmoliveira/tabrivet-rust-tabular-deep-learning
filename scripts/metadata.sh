#!/bin/sh
# Customize mdBook's default site-wide metadata without forking its HTML theme.
set -eu
base=${PAGES_BASE_URL:-}
base=${base%/}
cp theme/favicon.svg book/assets/mark.svg
if [ -n "$base" ]; then
    case "$base" in
        *[!a-zA-Z0-9./:_-]*)
            echo "Invalid Pages URL." >&2; exit 1 ;;
        https://?*) ;;
        *) echo "An HTTPS Pages URL is required." >&2; exit 1 ;;
    esac
    printf '%s\n' '<?xml version="1.0" encoding="UTF-8"?>' \
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">' > book/sitemap.xml
fi
for page in book/*.html; do
    slug=$(basename "$page" .html)
    # mdBook supplies a noindex sidebar iframe with no title or description.
    if [ "$slug" = toc ]; then continue; fi
    path="$slug.html"
    if [ "$slug" = index ]; then path=''; fi
    url="$base/$path"
    awk -F '\t' -v slug="$slug" -v url="$url" -v base="$base" '
        NR == FNR {
            if ($1 ~ /^start-[a-zA-Z-]+$/) {
                languages[++count] = substr($1, 7)
                if ($1 == slug) lang = substr($1, 7)
            }
            if ($1 == slug) {
                if (NF != 3 || $0 ~ /[<>&"]/ || title) exit 1
                title = $2
                summary = $3
            }
            next
        }
        /<html lang="en"/ && lang {
            sub(/lang="en"/, "lang=\"" lang "\"")
        }
        /<main>/ && lang == "ar" {
            sub(/<main>/, "<main dir=\"rtl\">")
        }
        /<nav id="mdbook-sidebar"/ && lang {
            sub(/<nav /, "<nav lang=\"en\" ")
        }
        /<div class="right-buttons">/ && slug != "404" && slug != "print" {
            print
            print "<a class=\"tr-lang\" href=\"languages.html\" lang=\"en\">Languages</a>"
            next
        }
        /<title>/ {
            if (slug == "print" || slug == "404") {
                print
                if (slug == "404") print "<meta name=\"robots\" content=\"noindex\">"
                skip = 1
                next
            }
            if (!title || !summary) exit 1
            print "<title>" title "</title>"
            print "<meta property=\"og:type\" content=\"website\">"
            print "<meta property=\"og:site_name\" content=\"TabRivet\">"
            print "<meta property=\"og:title\" content=\"" title "\">"
            print "<meta property=\"og:description\" content=\"" summary "\">"
            if (base) {
                print "<link rel=\"canonical\" href=\"" url "\">"
                if (lang || slug == "quickstart") {
                    print "<link rel=\"alternate\" hreflang=\"en\" href=\"" base "/quickstart.html\">"
                    for (i = 1; i <= count; i++) {
                        code = languages[i]
                        print "<link rel=\"alternate\" hreflang=\"" code "\" href=\"" base "/start-" code ".html\">"
                    }
                }
                print "<meta property=\"og:url\" content=\"" url "\">"
                print "<meta property=\"og:image\" content=\"" base "/assets/tabrivet.webp\">"
                print "<meta name=\"twitter:card\" content=\"summary_large_image\">"
            }
            titles++
            next
        }
        /<meta name="description"/ && !skip {
            print "<meta name=\"description\" content=\"" summary "\">"
            descriptions++
            next
        }
        { print }
        END { if (!skip && (titles != 1 || descriptions != 1)) exit 1 }
    ' design/metadata.tsv "$page" > "$page.tmp" || {
        echo "Check design/metadata.tsv and the generated head for $slug." >&2
        exit 1
    }
    mv "$page.tmp" "$page"
    if [ -n "$base" ] && [ "$slug" != print ] && [ "$slug" != 404 ]; then
        printf '  <url><loc>%s</loc></url>\n' "$url" >> book/sitemap.xml
    fi
done
if [ -n "$base" ]; then echo '</urlset>' >> book/sitemap.xml; fi
