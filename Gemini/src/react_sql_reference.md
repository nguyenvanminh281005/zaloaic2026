Thực thi một truy vấn SQL để khám phá hoặc phân tích dữ liệu. Bạn được tự viết SQL,
dùng bảng nguồn và các view từ bước trước. Sau mỗi truy vấn thành công, hệ thống tạo
một temporary view mới, trả tên view, schema và preview; dùng tên view đó như một bảng
trong các truy vấn tiếp theo. Hãy tách truy vấn thành các bước khi cần kiểm chứng hoặc
tái sử dụng; không bắt buộc tách mọi subquery.

Argument duy nhất `query: str`, bắt buộc. Engine thực thi là **DuckDB**, không phải SQLite.
Chỉ một SELECT, WITH ... SELECT hoặc phép tập hợp của SELECT. Tên bảng/cột dùng đúng
schema đã cung cấp, dạng chữ ASCII/số/underscore, không có namespace; quote identifier
bằng dấu nháy kép nếu cần. Literal chuỗi dùng nháy đơn, escape bằng hai nháy đơn.
Không dùng backtick, dấu ngoặc vuông kiểu SQLite để quote identifier.

Chương trình tự tạo `step_01`, `step_02`… bằng CREATE TEMP VIEW, không đặt tên view
trong SQL của bạn. View là truy vấn được đặt tên, **không materialize**, lần đọc sau
có thể tính lại. Kết quả đầy đủ từng lần chạy được lưu ngoài chat. Observation trả
`ok`, `view_name`, `schema` (name/type), `row_count`, `preview` tối đa 10 dòng,
`truncated` (dòng hoặc ô bị cắt), `runtime_ms`, `remaining_calls`. Ô chuỗi preview có
thể bị cắt ở 500 ký tự; chỉ tin đầy đủ khi truncated=false. Không có LIMIT ngầm trong
query gốc. Nếu cần đáp án lớn hơn preview, thu nhỏ thành JSON/chuỗi vẫn phải chú ý giới
hạn ô, hoặc truy vấn các phần cần thiết trong ngân sách. Lỗi trả ok=false, error và
remaining_calls, không giữ view/kết quả dở dang. Tối đa 20 giây/truy vấn, 512MB bộ nhớ
DuckDB, 2 threads, không spill ra đĩa; kết quả tối đa 64MiB và 256 cột,
preview tối đa 16000 byte. Hãy tổng hợp/lọc khi vượt
giới hạn. Nguồn chỉ đọc; không truy cập file/mạng, extension, bảng hệ thống hoặc hàm
có tác dụng phụ. Không thử lách lớp thực thi. Cả lỗi đều tốn lượt trong tổng 15 lượt.

## Chọn dữ liệu và biểu thức cơ bản

`SELECT [ALL|DISTINCT] expression [AS alias], ... FROM table [AS t]`.
ALL là mặc định, giữ dòng trùng; DISTINCT loại các dòng giống nhau trên toàn bộ cột
được chọn. `*`, `t.*` chọn cột; với JOIN nên ghi cột tường minh để tránh trùng tên.
Alias giúp tái sử dụng và đọc schema; tránh dựa vào tính năng alias mở rộng của
DuckDB nếu một CTE có thể làm rõ thứ tự tính. Ví dụ `SELECT item, qty * price AS amount
FROM sales`. Nên dùng AS và tên cột đơn giản cho view tiếp theo.

## Lọc và NULL (tương thích SQLite về cấu trúc)

WHERE lọc dòng trước GROUP BY. Dùng AND, OR, NOT và ngoặc để xác định ưu tiên;
NOT rồi AND rồi OR. So sánh `=`, `!=`, `<>`, `<`, `<=`, `>`, `>=`.
`x BETWEEN a AND b` gồm hai đầu; `x IN (a,b)` hoặc IN (SELECT ...), EXISTS
(SELECT ...) kiểm tra có dòng. Subquery IN phải một cột và kiểu tương thích.
`x IS NULL`, `x IS NOT NULL` kiểm tra NULL; `x = NULL` không đúng.
SQL có ba giá trị TRUE/FALSE/UNKNOWN: so sánh với NULL ra UNKNOWN, WHERE/HAVING
chỉ giữ TRUE. FALSE AND UNKNOWN là FALSE; TRUE OR UNKNOWN là TRUE; NOT UNKNOWN
vẫn UNKNOWN. NOT IN với tập có NULL có thể trả UNKNOWN, thường dùng NOT EXISTS
và điều kiện liên kết rõ ràng. Không biến NULL thành 0 nếu nghiệp vụ chưa cho phép.
DuckDB dùng `IS NOT DISTINCT FROM` để so sánh kể cả NULL (thay SQLite `IS` tổng quát).

`name LIKE 'A%'` dùng % (0 hoặc nhiều ký tự), _ (một ký tự);
`LIKE 'A!_%' ESCAPE '!'` tìm underscore thật. LIKE của DuckDB phân biệt hoa/thường;
SQLite mặc định khác với ASCII. Dùng LOWER hai vế hoặc DuckDB ILIKE nếu cần.
Không dùng SQLite GLOB/MATCH; `regexp_matches(text, pattern)` là lựa chọn DuckDB
cho regex và phải hiểu regex chứ không coi đó là LIKE.

## JOIN

`a INNER JOIN b ON a.id=b.id`: chỉ dòng khớp. `LEFT JOIN` giữ mọi dòng trái,
`RIGHT JOIN` giữ mọi dòng phải, `FULL OUTER JOIN` giữ cả hai bên, thiếu bên nào
thì điền NULL. RIGHT/FULL có trong DuckDB và SQLite hiện đại; không giả định SQLite
cũ có hỗ trợ. `CROSS JOIN` tích Descartes, không có điều kiện ON.
`JOIN ... USING (id)` dùng cùng tên cột; `NATURAL JOIN` tự chọn toàn bộ tên cột trùng,
tránh dùng khi không kiểm soát schema. ON là điều kiện ghép; WHERE chạy sau JOIN.
Điều kiện trên bên phải của LEFT JOIN đặt ở WHERE có thể làm mất dòng không khớp.
JOIN một–nhiều làm nhân dòng và cộng lặp số tiền phía một: kiểm tra grain/khóa,
tổng hợp từng phía trước khi nối hoặc dùng EXISTS nếu chỉ cần lọc sự tồn tại.

## Tổng hợp

`SELECT customer, SUM(amount) AS total FROM sales WHERE ... GROUP BY customer
HAVING SUM(amount)>0`. WHERE lọc dòng đầu vào; HAVING lọc nhóm sau tổng hợp.
DuckDB yêu cầu cột không aggregate phải GROUP BY; SQLite cho phép bare column
nhưng có thể lấy giá trị tùy ý, không dùng cách đó. `COUNT(*)` đếm dòng,
`COUNT(col)` bỏ NULL, `COUNT(DISTINCT col)` đếm giá trị khác nhau không NULL.
SUM, AVG, MIN, MAX bỏ NULL; SUM/AVG không có đầu vào thường ra NULL, COUNT ra 0.
`SUM(amount) FILTER (WHERE status='paid')` lọc riêng aggregate và giữ mẫu số khác.
`COUNT(DISTINCT order_id)` khác số dòng hàng. Nhiều cột dùng
`COUNT(DISTINCT (order_id, delivery_round))` trong DuckDB; đây không phải cú pháp
SQLite portable. Có thể SELECT DISTINCT các cặp trong CTE rồi COUNT(*).

## Sắp xếp và phân trang

`ORDER BY amount DESC NULLS LAST, item ASC LIMIT 10 OFFSET 0`.
ASC tăng, DESC giảm; NULLS FIRST/LAST chỉ rõ vị trí NULL. Mặc định DuckDB thường
NULLS LAST, SQLite có mặc định khác: luôn chỉ rõ nếu kết quả phụ thuộc NULL.
Không có ORDER BY thì không bảo đảm thứ tự, kể cả view. LIMIT giới hạn dòng cuối,
OFFSET bỏ số dòng đầu. Dùng `LIMIT count OFFSET skip`, không dùng `LIMIT skip,count`
của SQLite. Thêm tiêu chí phụ đúng rulebook để xử lý đồng hạng; không tự chọn tie-break.

## Subquery, CTE và phép tập hợp

Subquery vô hướng `(SELECT MAX(day) FROM sales)` phải trả một cột và tối đa một dòng;
0 dòng là NULL. DuckDB báo lỗi khi nhiều dòng, SQLite có thể chỉ lấy dòng đầu.
Subquery trong FROM cần alias: `FROM (SELECT ...) AS x`. Truy vấn tương quan tham
chiếu alias bên ngoài: `WHERE EXISTS (SELECT 1 FROM items i WHERE i.order_id=o.id)`.
`WITH x AS (SELECT ...) SELECT ... FROM x` tạo CTE trong đúng một query; dùng step
view cho các lần tool tiếp theo. `WITH RECURSIVE x(n) AS (SELECT 1 UNION ALL SELECT
n+1 FROM x WHERE n<10) SELECT * FROM x` cần điều kiện dừng chặt, có timeout.

UNION loại trùng, UNION ALL giữ trùng; INTERSECT giao, EXCEPT hiệu.
Các nhánh cần cùng số cột, đúng vị trí và kiểu tương thích (CAST tường minh).
Đặt ORDER BY/LIMIT ở query cuối; dùng ngoặc cho nhánh có ORDER BY/LIMIT riêng.
Đặt ngoặc để chỉ rõ ưu tiên phép tập hợp, không dựa vào khác biệt parser SQLite.

## Điều kiện, chuyển kiểu và số học

`CASE WHEN condition THEN a ELSE b END`, hoặc `CASE x WHEN v THEN a ELSE b END`;
không có ELSE thì trả NULL. `CAST(x AS DOUBLE)`, `CAST(x AS DECIMAL(18,2))`,
`CAST(x AS DATE)`. DuckDB strict hơn SQLite khi chuyển kiểu; `TRY_CAST(x AS DATE)`
trả NULL nếu sai. COALESCE(a,b,0) lấy giá trị đầu khác NULL; NULLIF(x,0) trả NULL
nếu x=0. Các nhánh CASE/COALESCE nên có cùng kiểu. SQLite INTEGER affinity không
phải hệ kiểu DuckDB; ngày trong nguồn có thể VARCHAR ISO, phải xem schema.

Toán tử `+ - * / %`, ngoặc và unary +/-. DuckDB `/` chia thực, `//` chia nguyên;
SQLite chia hai integer có thể cắt phần lẻ. Dùng `CAST(a AS DOUBLE)/NULLIF(b,0)`
để rõ ý nghĩa và tránh chia 0 (DuckDB có thể ra infinity/NaN, SQLite thường NULL).
`%` là phần dư; `||` nối chuỗi, NULL có thể lan truyền; COALESCE nếu muốn chuỗi rỗng.
ROUND(x,n), ABS(x), CEIL(x), FLOOR(x), TRUNC(x), POWER(x,n), SQRT(x).
Làm tròn theo rulebook; DECIMAL giúp tránh sai số nhị phân tiền tệ.

## Window (DuckDB hỗ trợ toàn bộ các nhóm dưới đây)

`SUM(amount) OVER (PARTITION BY customer ORDER BY day ROWS BETWEEN UNBOUNDED
PRECEDING AND CURRENT ROW)` giữ dòng và tính lũy kế. `WINDOW w AS (PARTITION BY
customer ORDER BY day)` cho phép `SUM(amount) OVER w`.
PARTITION BY chia nhóm; ORDER BY trong OVER khác ORDER BY kết quả cuối.
ROWS đếm dòng vật lý, RANGE dựa trên khoảng giá trị sắp xếp (với offset thường
cần một khóa số/ngày), GROUPS đếm nhóm peer có cùng khóa sắp xếp.
Biên frame: UNBOUNDED PRECEDING, `n PRECEDING`, CURRENT ROW, `n FOLLOWING`,
UNBOUNDED FOLLOWING; `BETWEEN ... AND ...`. RANGE theo ngày có thể dùng
`RANGE BETWEEN INTERVAL '7 days' PRECEDING AND CURRENT ROW`.
`EXCLUDE CURRENT ROW`, `EXCLUDE GROUP`, `EXCLUDE TIES`, `EXCLUDE NO OTHERS`
loại dòng hiện tại/peer tương ứng khỏi frame. Không phải mọi bản SQLite đều có
cùng khả năng kiểu/INTERVAL. Frame mặc định có ORDER BY thường gồm peer tới dòng
hiện tại; ghi frame tường minh nếu cần toàn partition hoặc xử lý ngày trùng.

ROW_NUMBER() đánh số riêng từng dòng (cần tie-break ổn định), RANK() đồng hạng
có nhảy số, DENSE_RANK() không nhảy số. LAG(col,1,default), LEAD(col,1,default)
lấy trước/sau trong partition. FIRST_VALUE(col), LAST_VALUE(col) phụ thuộc frame;
muốn giá trị cuối partition dùng ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED
FOLLOWING. NTILE(n) chia bucket. COUNT/SUM/AVG/MIN/MAX có thể dùng OVER làm
aggregate window; GROUP BY gộp dòng còn window giữ dòng. Lọc theo window bằng
CTE rồi WHERE, tránh đặt window ngay trong WHERE. DuckDB có QUALIFY nhưng CTE
dễ chuyển giữa engine hơn.

## Chuỗi, ngày giờ và JSON

Chuỗi: LOWER(s), UPPER(s), TRIM(s), LTRIM(s), RTRIM(s), LENGTH(s),
SUBSTR(s,start,len)/SUBSTRING(s,start,len) (vị trí bắt đầu 1), REPLACE(s,a,b),
CONCAT(a,b), CONCAT_WS(separator,a,b), INSTR(s,needle), SPLIT_PART(s,sep,n).
REGEXP_MATCHES(s,pattern), REGEXP_REPLACE(s,pattern,replacement,'g'),
REGEXP_EXTRACT(s,pattern,group). STRING_AGG(s,separator ORDER BY key) tổng hợp
chuỗi trong DuckDB; SQLite GROUP_CONCAT có khác biệt về thứ tự/options.

Ngày: dùng DATE '2026-08-24', TIMESTAMP '2026-08-24 12:00:00', CAST/TRY_CAST.
Không dùng SQLite `date(s,'+1 day')`, `datetime(...)`, JULIANDAY hay UNIXEPOCH.
DuckDB: `CAST(s AS DATE) + INTERVAL '1 day'`, `date_trunc('month', d)`,
`date_part('year',d)`, `date_diff('day',a,b)` (đếm ranh giới đơn vị),
`date_add(d, INTERVAL '1 month')`, `last_day(d)`, `make_date(y,m,d)`.
`strftime(d,'%Y-%m')`: thứ tự argument là ngày rồi format, khác cách SQLite
thường dùng `strftime('%Y-%m',d)`. `strptime(s,'%d/%m/%Y')` parse hoặc
`try_strptime` khi dữ liệu lỗi. Dùng `epoch(timestamp)` cho giây Unix.
YEAR/MONTH/DAY/HOUR/MINUTE/SECOND và EXTRACT(YEAR FROM d) dùng được.
Không lấy current_date/now làm mốc câu hỏi: luôn dùng literal từ as_of_date.
Lọc timestamp theo khoảng nửa mở `[start, next_day)` để giữ cả ngày cuối.

JSON: `json_valid(s)`, `json_extract(s,'$.key')` trả JSON,
`json_extract_string(s,'$.key')` trả VARCHAR, `json_value(s,'$.key')` lấy scalar,
`json_exists(s,'$.key')`, `json_type(s)`, `json_array_length(s)`, `json_keys(s)`,
`json_object('key',value)`, `json_array(a,b)`, `to_json(value)`.
JSON path index array bắt đầu 0, khác LIST/ARRAY SQL DuckDB thường bắt đầu 1.
JSON sai có thể lỗi: lọc/TRY_CAST trước. SQLite `json_extract` có kiểu scalar
khác; không giả định cùng kiểu, dùng json_extract_string rồi TRY_CAST.
Toán tử JSON `->` có ưu tiên thấp, dùng ngoặc nếu sử dụng; hàm rõ ràng dễ đọc hơn.
Tài liệu này chỉ bao phủ các hàm đã được lớp thực thi cho phép; hàm mới không
trong allowlist sẽ trả lỗi để sửa, dù DuckDB có hỗ trợ.

## Nhóm quản trị/ghi dữ liệu — KHÔNG ĐƯỢC PHÉP

CREATE (không phải COREATE) tạo object, ALTER đổi cấu trúc, DROP (không phải DRP)
xóa object. INSERT thêm dòng, UPDATE sửa, DELETE xóa, REPLACE kiểu SQLite thay
dòng (DuckDB có INSERT OR REPLACE). ATTACH/DETACH nối/ngắt database; PRAGMA kiểm
tra/đổi cấu hình; BEGIN/COMMIT/ROLLBACK quản lý transaction; VACUUM bảo trì file.
Tất cả đều bị cấm qua tool này, kể cả PRAGMA chỉ đọc hoặc transaction.
COPY, EXPORT/IMPORT, INSTALL/LOAD extension, CALL, SET/RESET, secret và mọi DDL/DML
đều bị cấm. Hệ thống tự quản lý CREATE/DROP TEMP VIEW; đó không phải quyền của agent.
Không dùng read_csv/read_parquet/read_text, glob, query/query_table, http, sqlite_scan,
getenv, nextval/setval hoặc hàm truy cập file/mạng/trạng thái bên ngoài.
